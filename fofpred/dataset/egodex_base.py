import io
import pathlib
import random
from typing import Callable, Optional

import h5py
import torch
import tqdm
from PIL import Image
from torchcodec import decoders


def resize_frames(frames, scale=5, new_size=None):
    if new_size is None:
        new_size = (int(frames.shape[-2] / scale), int(frames.shape[-1] / scale))
    resized = torch.nn.functional.interpolate(frames, size=new_size, mode="bilinear")
    return resized


class EgodexBaseDataset:
    """
    Base dataset class for EgoDex dataset.

    This class handles loading and processing of EgoDex video data with annotations,
    including camera intrinsics, extrinsics, and language descriptions.
    """

    def __init__(
        self,
        dataset_root: str,
        split: str = "train",
        frame_count: int = 6,
        frame_skip: int = 6,
        scale_factor: float = 3.75,
        resize_frames: Optional[float] = None,
        verbose: bool = False,
        frame_transform: Optional[Callable] = None,
    ):
        """
        Initialize the EgoDex dataset loader.

        Args:
            dataset_root (str): Path to the dataset root directory.
            split (str): Split to load: train / validation / test.
            frame_count (int): Number of consecutive frames to sample.
            frame_skip (int): Frame skip factor for sampling.
            scale_factor (float): Factor to scale down frames for processing.
            resize_frames (Optional[float]): Factor to scale down frames for processing.
            verbose (bool): Whether to print verbose information.
            frame_transform (Optional[Callable]): Transform to apply to frames.
        """
        self.dataset_root = dataset_root
        self.split = split
        self.frame_count = frame_count
        self.frame_skip = frame_skip
        self.scale_factor = scale_factor
        self.resize_frames = resize_frames
        self.verbose = verbose
        self.frame_transform = frame_transform

        # Load dataset samples

        self.sample_list = self._process_dataset()

        if self.verbose:
            print(f"Loaded EgoDex dataset with {len(self.sample_list)} samples")

    def _process_dataset(self):
        sample_list = []
        dataset_path = pathlib.Path(self.dataset_root)

        # 🌟 Find all .mp4 files recursively in one optimized search
        video_paths = list(dataset_path.rglob("*/*.mp4"))

        if self.verbose:
            print(f"Found {len(video_paths)} video files")
            # Wrap the list for the progress bar if tqdm is used
            iterable_paths = tqdm.tqdm(video_paths)
        else:
            iterable_paths = video_paths

        for video_path in iterable_paths:
            # Construct the expected annotation path
            annotation_path = video_path.with_suffix(".hdf5")

            # Extract required information from the Path object
            video_id = video_path.stem  # "video_001"
            # Get the parent directory path, e.g., /root/task_A/subtask_1
            task_dir = str(video_path.parent)

            sample = {
                "video_path": str(video_path),
                "annotation_path": str(annotation_path),
                "video_id": video_id,
                "task_dir": task_dir,
            }
            sample_list.append(sample)

        if self.verbose:
            print(f"Created {len(sample_list)} samples (one per video)")

        return sample_list

    def _load_annotation(self, annotation_path):
        """Load annotation data from HDF5 file."""
        try:
            with h5py.File(annotation_path, "r") as f:
                # Load language description
                caption = f.attrs.get("llm_description", "")

                # Load camera intrinsics
                intrinsics = f["camera"]["intrinsic"][()]

                # Load camera extrinsics
                extrinsics = f["transforms"]["camera"][()]

                return {
                    "caption": caption,
                    "intrinsics": intrinsics,
                    "extrinsics": extrinsics,
                }
        except Exception as e:
            if self.verbose:
                print(f"Error loading annotation {annotation_path}: {e}")
            return None

    def _load_frames(self, video_path):
        """Load and process frames from video with efficient random sampling."""

        decoder = decoders.VideoDecoder(video_path)
        total_frames = len(decoder)

        # Calculate the maximum starting index considering frame skip and frame count
        max_start_idx = total_frames - (self.frame_count * self.frame_skip)
        start_idx = random.randint(0, max(1, max_start_idx) - 1)

        end_idx = start_idx + (self.frame_count * self.frame_skip)
        sampled_indices = list(range(start_idx, end_idx, self.frame_skip))
        sampled_indices = [min(idx, total_frames - 1) for idx in sampled_indices if idx < total_frames]

        if len(sampled_indices) < self.frame_count:
            sampled_indices = sampled_indices + sampled_indices[-1:] * (self.frame_count - len(sampled_indices))

        frames = decoder.get_frames_at(indices=sampled_indices).data / 255.0
        frames = resize_frames(frames, scale=self.scale_factor, new_size=self.resize_frames)

        if self.frame_transform is not None:
            frames = self.frame_transform(frames)

        return frames

    def get_sample(self, index):
        """Get a sample by index with random frame sampling."""
        if index >= len(self.sample_list):
            raise IndexError(f"Index {index} out of range for dataset of size {len(self.sample_list)}")

        sample = self.sample_list[index]

        # Load frames with random sampling
        frames = self._load_frames(sample["video_path"])

        # Load annotation
        annotation = self._load_annotation(sample["annotation_path"])

        # Create result
        result = {
            "frames": frames,
            "caption": annotation["caption"],
            "intrinsics": annotation["intrinsics"],
            "extrinsics": annotation["extrinsics"],
            "video_id": sample["video_id"],
            "task_dir": sample["task_dir"],
            "video_path": sample["video_path"],
        }

        return result

    def get_full_episode(self, index):
        """Get full episode data (same as get_sample for EgoDex)."""
        sample = self.sample_list[index]
        all_frames = decoders.VideoDecoder(sample["video_path"])
        all_frames = all_frames[:].data
        return all_frames

    def visualize_sample(self, index, resize=None, full_episode=False):
        """Visualize a sample as a GIF."""
        if full_episode:
            frames = self.get_full_episode(index)
        else:
            sample = self.get_sample(index)
            frames = sample["frames"]

        # Convert to PIL Images
        if isinstance(frames, torch.Tensor):
            frames = [Image.fromarray((frame.permute(1, 2, 0).numpy())) for frame in frames]

        self.visualize_frame_list(frames, resize)

    @staticmethod
    def visualize_frame_list(frame_list, resize=None, duration=100, loop=0):
        """Visualize a list of frames as a GIF."""
        if not frame_list:
            print("Error: The list of frames is empty.")
            return

        if resize is not None:
            frame_list = [frame.resize(resize) for frame in frame_list]

        # Create GIF
        buffer = io.BytesIO()
        frame_list[0].save(
            buffer, format="GIF", save_all=True, append_images=frame_list[1:], duration=duration, loop=loop
        )
        buffer.seek(0)

        # Display
        try:
            from IPython import display

            display.display(display.Image(data=buffer.getvalue()))
        except ImportError:
            print("IPython display not available")

    def __len__(self):
        """Return the number of samples in the dataset."""
        return len(self.sample_list)

    def __getitem__(self, index):
        """Get a sample by index (for PyTorch DataLoader compatibility)."""
        return self.get_sample(index)


if __name__ == "__main__":
    # Example usage of EgoDexBaseDataset with efficient random frame sampling
    dataset_root = "/fsx/sfr/data/kanchana/egodex"

    # Initialize dataset with efficient random consecutive frame sampling
    dataset = EgodexBaseDataset(
        dataset_root=dataset_root,
        split="train",
        frame_count=6,  # Number of consecutive frames to sample
        frame_skip=1,  # Frame skip factor (1 = consecutive frames)
        scale_factor=3.75,
        verbose=True,
    )

    print(f"Dataset loaded with {len(dataset)} samples (one per video)")

    # Get first few samples to demonstrate efficient random frame sampling
    for i in range(min(3, len(dataset))):
        sample = dataset[i]

        if sample is not None:
            print(f"\nSample {i}:")
            print(f"  Video ID: {sample['video_id']}")
            print(f"  Caption: {sample['caption']}")
            print(f"  Frames shape: {sample['frames'].shape}")
            print(f"  Intrinsics shape: {sample['intrinsics'].shape}")
            print(f"  Extrinsics shape: {sample['extrinsics'].shape}")

    # Test random sampling - get the same video multiple times
    print("\n--- Testing efficient random sampling ---")
    video_id = dataset[0]["video_id"]
    print(f"Getting multiple samples from video {video_id}:")

    for i in range(3):
        sample = dataset[0]  # Same video, different random frames
        print(f"  Sample {i}: frames shape {sample['frames'].shape}")

    # Visualize sample
    VISUALIZE = False
    if VISUALIZE:
        dataset.visualize_sample(0, full_episode=False)
