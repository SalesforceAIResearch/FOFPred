import glob
import json
import os
from typing import Dict, Optional, Tuple

import cv2
import einops
import numpy as np
import torch
from PIL import Image
from torchcodec import decoders

from fofpred.dataset.ssv2 import flow_utils


def compensate_flow_for_camera_motion_tensor_with_dense_flow(
    raw_flow_tensors: torch.Tensor,  # (B_flow, 2, H_flow, W_flow) - RAFT output (dx, dy)
    homography_ransac_threshold: float = 5.0,
    flow_sampling_stride: int = 8,  # New parameter: stride for sampling points from flow
    min_points_for_homography: int = 4,  # Minimum points required for findHomography
    apply_post_compensation_threshold: bool = True,  # New parameter to control
    post_compensation_noise_threshold: float = 0.5,  # New parameter for threshold value
) -> torch.Tensor:
    """
    Compensates dense optical flow tensors for camera motion using homography,
    leveraging the dense flow itself to derive correspondences.

    Args:
        raw_flow_tensors (torch.Tensor): The dense optical flow vectors (dx, dy)
            output from RAFT. Shape: (B_flow, 2, H_flow, W_flow).
            Note: B_flow = B_video - 1.
        homography_ransac_threshold (float, optional): RANSAC reprojection threshold for
                                                      cv2.findHomography. Defaults to 5.0.
        flow_sampling_stride (int, optional): The stride to use when sampling points
                                              from the dense flow field. Larger stride
                                              means fewer points. Defaults to 8.
        min_points_for_homography (int, optional): Minimum number of points required
                                                   to estimate a homography. Defaults to 4.

    Returns:
        torch.Tensor: The optical flow tensors compensated for camera motion.
                      Same shape as raw_flow_tensors.
    """

    compensated_flow_tensors = []
    device = raw_flow_tensors.device

    # Get flow field dimensions
    _, _, H_flow, W_flow = raw_flow_tensors.shape

    # Generate a grid of pixel coordinates for the flow field
    # This represents the (x, y) coordinates for each flow vector in the source frame
    # We will sample from this grid
    xv_full, yv_full = torch.meshgrid(torch.arange(W_flow), torch.arange(H_flow), indexing="xy")

    # Stack them to get (H_flow, W_flow, 2) grid of (x,y) coordinates
    # Then flatten to (N_pixels, 2)
    source_flow_points_flat_tensor = torch.stack((xv_full, yv_full), dim=-1).float().to(device).view(-1, 2)
    source_flow_points_flat_np = source_flow_points_flat_tensor.cpu().numpy().astype(np.float32)

    # Pre-sample the points to be used for homography estimation
    # This reduces redundant calculations in the loop
    sampled_indices_h = torch.arange(0, H_flow, flow_sampling_stride)
    sampled_indices_w = torch.arange(0, W_flow, flow_sampling_stride)
    xv_sampled, yv_sampled = torch.meshgrid(sampled_indices_w, sampled_indices_h, indexing="xy")

    # These are the source points (p0) for homography estimation
    p0_sampled_tensor = torch.stack((xv_sampled, yv_sampled), dim=-1).float().to(device).view(-1, 2)
    p0_sampled_np = p0_sampled_tensor.cpu().numpy().astype(np.float32)

    # Iterate through each frame pair
    for i in range(raw_flow_tensors.shape[0]):
        raw_flow_tensor_i = raw_flow_tensors[i]  # Flow from prev_frame to current_frame

        # --- Use dense flow to get correspondences for homography estimation ---
        # The flow vector at (x,y) indicates the displacement (dx, dy)
        # So, if a point is at (x,y) in the previous frame, its correspondence
        # in the current frame is (x + dx, y + dy).

        # Get the flow vectors for the sampled points
        # Need to convert sampled_indices_h/w to match flow tensor indexing (C, H, W)
        # Permute raw_flow_tensor_i to (H_flow, W_flow, 2) for easier indexing
        flow_vectors_at_sampled_points = raw_flow_tensor_i.permute(1, 2, 0)[
            sampled_indices_h[:, None], sampled_indices_w
        ].reshape(-1, 2)  # Selects values at sampled (h,w) and flattens

        # Calculate the corresponding points (p1) in the current frame
        # p1 = p0 + flow_vectors
        p1_sampled_tensor = p0_sampled_tensor + flow_vectors_at_sampled_points
        p1_sampled_np = p1_sampled_tensor.cpu().numpy().astype(np.float32)

        # Ensure we have enough points for homography estimation
        if len(p0_sampled_np) < min_points_for_homography:
            print(f"Warning: Not enough sampled points ({len(p0_sampled_np)}) for homography estimation in frame {i}.")
            compensated_flow_tensors.append(raw_flow_tensor_i)
            continue

        # --- Estimate the Homography (Camera Motion) ---
        H_camera_motion, mask = cv2.findHomography(
            p0_sampled_np, p1_sampled_np, cv2.RANSAC, homography_ransac_threshold
        )

        if H_camera_motion is None:
            print(f"Warning: Homography estimation failed for frame {i} (could not find enough inliers).")
            compensated_flow_tensors.append(raw_flow_tensor_i)
            continue

        # --- Compensate All Optical Flow for Camera Motion ---
        # Calculate where the original grid points would move due to camera motion
        # Reshape for perspectiveTransform: (N_pixels, 1, 2)
        points_transformed_by_camera_np = cv2.perspectiveTransform(
            source_flow_points_flat_np.reshape(-1, 1, 2), H_camera_motion
        ).reshape(-1, 2)  # Reshape back to (N_pixels, 2)

        # Convert camera-transformed points back to tensor
        points_transformed_by_camera_tensor = torch.from_numpy(points_transformed_by_camera_np).float().to(device)

        # Calculate the camera-induced flow vectors for each point in the grid
        # This is (transformed_x - original_x, transformed_y - original_y)
        camera_flow_vectors = points_transformed_by_camera_tensor - source_flow_points_flat_tensor

        # Reshape camera_flow_vectors to (2, H_flow, W_flow) for element-wise subtraction
        camera_flow_vectors_reshaped = camera_flow_vectors.view(H_flow, W_flow, 2).permute(2, 0, 1)  # H,W,C -> C,H,W

        # Subtract camera-induced flow from raw flow to get compensated (object-only) flow
        compensated_flow_tensor_i = raw_flow_tensor_i - camera_flow_vectors_reshaped

        # --- Apply post-compensation thresholding here ---
        if apply_post_compensation_threshold:
            flow_magnitude_compensated = torch.norm(compensated_flow_tensor_i, dim=0)
            noise_mask_compensated = flow_magnitude_compensated < post_compensation_noise_threshold
            compensated_flow_tensor_i[0][noise_mask_compensated] = 0.0  # dx
            compensated_flow_tensor_i[1][noise_mask_compensated] = 0.0  # dy

        compensated_flow_tensors.append(compensated_flow_tensor_i)

    # Stack all compensated flow tensors along the batch dimension
    if not compensated_flow_tensors:
        # If no flow was processed (e.g., due to all warnings), return an empty_like tensor
        # or raise an error depending on desired behavior.
        print("Warning: No flow tensors were compensated. Returning empty_like raw_flow_tensors.")
        return torch.empty_like(raw_flow_tensors)

    return torch.stack(compensated_flow_tensors, dim=0)


class SSv2Dataset:
    def __init__(
        self,
        json_path: str,
        video_dir: str,
        num_frames: int = 8,
        frame_dims: tuple = (64, 64),
        flow_dir: Optional[str] = None,
        obj_flow_dir: Optional[str] = None,
        flow_mag_path: Optional[str] = None,
    ):
        """
        Initialize the SSv2 dataset loader using Decord.

        Args:
            json_path (str): Path to the JSON file containing video ID to label mappings.
            video_dir (str): Path to the directory containing WebM videos.
            num_frames (int): Number of frames to load for each video.
            frame_dims (tuple): Dimensions to resize the frames to.
            flow_dir (str): Path to the directory containing flow images.
            obj_flow_dir (str): Path to the directory containing object flow images.
            flow_mag_path (str): Path to the file containing flow magnitudes.
        """
        self.json_path = json_path
        self.video_dir = video_dir
        self.data = self._load_json(self.json_path)
        self.id_mapping = {y["id"]: x for x, y in enumerate(self.data)}
        self.num_frames = num_frames
        self.frame_dims = frame_dims
        self.flow_dir = flow_dir
        self.object_flow_dir = obj_flow_dir
        self.flow_mag_path = flow_mag_path
        self.flow_mag_data = self._load_json(self.flow_mag_path) if self.flow_mag_path is not None else None

    @staticmethod
    def _load_json(file_path) -> Dict[str, str]:
        """Load video ID to label mapping from JSON file."""
        with open(file_path, "r") as f:
            data = json.load(f)
        return data  # {video_id: label}

    def get_video_path(self, video_id: str) -> str:
        """Return the full path to a video file given its ID."""
        return os.path.join(self.video_dir, f"{video_id}.webm")

    def resize_frames(self, frames: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.interpolate(
            frames,
            size=self.frame_dims,
            mode="bilinear",
            align_corners=False,
        )

    def load_video_frames(self, video_id: str) -> np.ndarray:
        """
        Load video frames using PyAV.

        Args:
            video_id (str): Video ID.

        Returns:
            Numpy array of shape (num_frames, H, W, 3).
        """
        video_path = self.get_video_path(video_id)
        decoder = decoders.VideoDecoder(video_path)
        total_frames = decoder.metadata.num_frames
        frames = decoder.get_frames_in_range(0, total_frames, 1).data

        return frames

    def load_flow_images(self, video_id: str) -> np.ndarray:
        flow_paths = sorted(glob.glob(f"{self.flow_dir}/{video_id}/*.png"))
        flow_img_list = [flow_utils.read_flow_kitti(path)[0] for path in flow_paths]
        flow_tensor = torch.stack([torch.from_numpy(flow_img) for flow_img in flow_img_list])
        return flow_tensor

    def load_flow_mag(self, video_id: str) -> np.ndarray:
        flow_mag = self.flow_mag_data[video_id]
        return torch.from_numpy(np.array(flow_mag)).float()

    def __len__(self) -> int:
        """Return the number of videos in the dataset."""
        return len(self.data)

    def __getitem__(self, index: int) -> Tuple[str, np.ndarray, str]:
        """
        Get video frames and label by index.

        Args:
            index (int): Index of the video in the dataset.

        Returns:
            Tuple of (video ID, frames (numpy array), label).
        """
        current_datum = self.data[index]
        video_id = current_datum["id"]
        caption = current_datum["label"].capitalize()
        frames = self.load_video_frames(video_id)

        aux_info = {}
        if self.flow_dir is not None:
            aux_info["flow"] = self.load_flow_images(video_id)
        if self.flow_mag_path is not None:
            aux_info["flow_mag"] = self.load_flow_mag(video_id)

        return video_id, frames, caption, aux_info

    def from_id(self, index: str):
        index = self.id_mapping[index]
        return self[index]

    @staticmethod
    def vis_frames(frames, rows=1):
        vis = einops.rearrange(frames, "(t1 t2) c h w -> (t1 h) (t2 w) c", t1=rows)
        return Image.fromarray(np.array(vis))

    @staticmethod
    def vis_frames_gif(frames, duration=500):
        frames = einops.rearrange(frames, "b c h w -> b h w c")
        frames = [Image.fromarray(np.array(x)) for x in frames]
        return flow_utils.as_gif_in_memory(frames, duration=duration)


# Example Usage
if __name__ == "__main__":
    DATASET_ROOT = "/export/share/kranasinghe/dataset/ssv2"
    SPLIT = ["train", "validation"][1]
    dataset = SSv2Dataset(
        json_path=f"{DATASET_ROOT}/labels/{SPLIT}.json",
        video_dir=f"{DATASET_ROOT}/videos/",
        frame_dims=(256, 256),
        flow_dir=f"{DATASET_ROOT}/optical_flow/{SPLIT}",
        obj_flow_dir=f"{DATASET_ROOT}/object_flow/{SPLIT}",
        flow_mag_path=f"{DATASET_ROOT}/optical_flow/{SPLIT}_flow_mag.json",
    )

    # Example: Get one video.
    video_id, frames, label, aux_info = dataset[0]
    print(f"Video ID: {video_id}, Label: {label}, Frames Shape: {frames.shape if frames.size else 'None'}")
    print(f"Flow Shape: {aux_info['flow'].shape if 'flow' in aux_info else 'None'}")
    print(f"Flow Mag: {aux_info['flow_mag'].shape if 'flow_mag' in aux_info else 'None'}")

    from IPython import display

    display.Image(dataset.vis_frames_gif(frames, duration=500))

    vis_video = einops.rearrange(frames, "b c h w -> b h w c")
    vis_images = [
        flow_utils.visualize_flow_vectors_as_PIL(im, flow, step=16)
        for im, flow in zip(vis_video[:-1], aux_info["flow"])
    ]
    display.Image(flow_utils.as_gif_in_memory(vis_images, duration=500))
