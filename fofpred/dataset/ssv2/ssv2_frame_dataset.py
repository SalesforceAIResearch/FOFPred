import os
import random
from typing import Callable, List, Optional

import numpy as np
import torch
import tqdm
from torchcodec import decoders
from torchvision import transforms

from fofpred.dataset.ssv2 import flow_utils, ssv2_dataset

FILTER_CATEGORIES = [
    "Moving [something] away from the camera",
    "Moving [something] towards the camera",
    "Moving [something] down",
    "Moving [something] up",
    "Pulling [something] from left to right",
    "Pulling [something] from right to left",
    "Pushing [something] from left to right",
    "Pushing [something] from right to left",
]


class SSv2FrameDataset(ssv2_dataset.SSv2Dataset):
    def __init__(
        self,
        flow_mag_thresh: int = 20,
        frame_transform: Optional[Callable] = None,
        flow_transform: Optional[Callable] = None,
        text_emb_path: Optional[str] = None,
        filter_categories: Optional[List[str]] = None,
        tokenize_func: Optional[Callable] = None,
        shuffle: bool = False,
        frame_count: int = 1,
        add_first_frame: bool = False,
        flow_count: int = 1,
        get_future_frames: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.flow_mag_thresh = flow_mag_thresh
        self.filter_categories = filter_categories
        self.filter_by_category()
        self.keep_ids = set([x["id"] for x in self.data])
        self.frame_data = self.get_rearranged_data()
        self.shuffle = shuffle
        self.frame_count = frame_count
        self.add_first_frame = add_first_frame
        self.flow_count = flow_count
        self.get_future_frames = get_future_frames
        if self.shuffle:
            random.shuffle(self.frame_data)

        self.frame_transform = frame_transform
        self.flow_transform = flow_transform
        self.text_emb_path = text_emb_path
        self.text_emb_dict = np.load(text_emb_path, allow_pickle=True).item() if text_emb_path is not None else None
        self.tokenize_func = tokenize_func

    def get_rearranged_data(self):
        new_data = []
        for vid_id, flow_mag_list in self.flow_mag_data.items():
            if vid_id not in self.keep_ids:
                continue
            filtered_frames = [
                (vid_id, idx, mag) for idx, mag in enumerate(flow_mag_list) if mag > self.flow_mag_thresh
            ]
            new_data.extend(filtered_frames)
        return new_data

    def filter_by_category(self):
        if self.filter_categories is None:
            return None
        else:
            keep_set = set(self.filter_categories)
            self.data = [x for x in self.data if x["template"] in keep_set]
            self.id_mapping = {y["id"]: x for x, y in enumerate(self.data)}

    def load_single_frame(self, video_id: str, frame_idx: int):
        video_path = self.get_video_path(video_id)
        decoder = decoders.VideoDecoder(video_path)
        frames = decoder[frame_idx]
        return frames

    def load_multi_frames(self, video_id: str, frame_idx: int, get_first: bool = False):
        video_path = self.get_video_path(video_id)
        decoder = decoders.VideoDecoder(video_path)
        if self.get_future_frames:
            frames = decoder[frame_idx : frame_idx + self.flow_count]
            return frames, 0
        start_idx = max(0, frame_idx - self.frame_count + 1)
        frames = decoder[start_idx : frame_idx + 1]
        frame_missing = frame_idx - self.frame_count + 1  # handle 0 index.
        if frame_missing < 0:
            frames = [frames[:1] for _ in range(abs(frame_missing))] + [frames]
            frames = torch.cat(frames, dim=0)
        assert len(frames) == self.frame_count, f"Expected {self.frame_count} frames, got {len(frames)}"
        if get_first:
            frame_one = decoder[0]
        else:
            frame_one = 0
        return frames, frame_one

    def load_single_flow(self, video_id: str, frame_idx: int):
        flow_path = f"{self.flow_dir}/{video_id}/of_{frame_idx:04d}.png"
        flow_image = flow_utils.read_flow_kitti(flow_path)[0]
        flow_tensor = torch.from_numpy(flow_image).float()
        return flow_tensor

    def load_multi_flows(self, video_id: str, frame_idx: int):
        flow_list = []
        for offset in range(0, self.flow_count):
            flow_path = f"{self.flow_dir}/{video_id}/of_{frame_idx + offset:04d}.png"
            if os.path.exists(flow_path):
                flow_image = flow_utils.read_flow_kitti(flow_path)[0]
                flow_tensor = torch.from_numpy(flow_image).float()
                flow_list.append(flow_tensor)
            else:
                flow_list.append(flow_list[-1])
        return flow_list

    def __len__(self):
        return len(self.frame_data)

    def __getitem__(self, index: int):
        video_id, frame_idx, flow_mag = self.frame_data[index]
        vid_index = self.id_mapping[video_id]
        label = self.data[vid_index]["label"]
        text_label = label

        if self.tokenize_func is not None:
            label = self.tokenize_func([label])
        elif self.text_emb_dict is not None:
            label = self.text_emb_dict[label]

        if self.frame_count == 1:
            frame = self.load_single_frame(video_id, frame_idx)
            frame_one = 0
            if self.frame_transform is not None:
                frame = self.frame_transform(frame)
            frames = [frame]
        else:
            frames, frame_one = self.load_multi_frames(video_id, frame_idx, get_first=self.add_first_frame)
            if self.frame_transform is not None:
                frames = [self.frame_transform(x) for x in frames]  # has t dim
            if self.add_first_frame:
                frame_one = self.frame_transform(frame_one)

        if self.flow_count == 1:
            flow = self.load_single_flow(video_id, frame_idx)
            if self.flow_transform is not None:
                flow = self.flow_transform(flow)
        else:
            flow = self.load_multi_flows(video_id, frame_idx)
            if self.flow_transform is not None:
                flow = [self.flow_transform(x) for x in flow]

        aux_info = {
            "flow_mag": flow_mag,
            "video_id": video_id,
            "frame_idx": frame_idx,
            "video_index": vid_index,
            "text_label": text_label,
            "frame_one": frame_one,
        }

        return frames, label, flow, aux_info


if __name__ == "__main__":
    DATASET_ROOT = "/fsx/sfr/data/kanchana/ssv2_dataset"
    SPLIT = ["train", "validation"][1]
    IMAGE_SIZE = 256
    target_size = (IMAGE_SIZE, IMAGE_SIZE)

    frame_transform = transforms.Compose(
        [
            transforms.ConvertImageDtype(torch.float32),  # Converts uint8 [0, 255] to float32 [0.0, 1.0]
            transforms.Resize(target_size, antialias=True),
            # transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),  # Normalize to [-1, 1]
        ]
    )

    flow_dim = IMAGE_SIZE
    flow_transform = transforms.Compose(
        [
            # transforms.Lambda(lambda x: (x + flow_dim) / (flow_dim * 2)),
            transforms.Lambda(lambda x: x.permute(2, 0, 1)),
            transforms.Resize(target_size, antialias=True),
        ]
    )

    frame_dataset = SSv2FrameDataset(
        flow_mag_thresh=20,
        json_path=f"{DATASET_ROOT}/labels/{SPLIT}.json",
        video_dir=f"{DATASET_ROOT}/videos/",
        flow_dir=f"{DATASET_ROOT}/optical_flow/{SPLIT}",
        flow_mag_path=f"{DATASET_ROOT}/optical_flow/{SPLIT}_flow_mag.json",
        text_emb_path=f"{DATASET_ROOT}/labels/ssv2_{SPLIT}_use_embeddings.npy",
        frame_transform=frame_transform,
        flow_transform=flow_transform,
        flow_count=4,
        # filter_categories=FILTER_CATEGORIES,
    )

    print(f"Loaded dataset with videos: {len(frame_dataset.data)}")

    frame, label, flow, aux_info = frame_dataset[1]
    if isinstance(flow, list):
        flow = torch.stack(flow)
    print(f"Frame Shape: {frame.shape}. Type: {frame.dtype}. Range: {frame.min()}, {frame.max()}")
    print(f"Label: {label if isinstance(label, str) else label.shape}")
    print(f"Flow Shape: {flow.shape}. Type: {flow.dtype}. Range: {flow.min()}, {flow.max()}")
    print(f"Flow Mag: {aux_info['flow_mag']}")

    dataloader = torch.utils.data.DataLoader(
        frame_dataset, batch_size=16, shuffle=True, num_workers=os.cpu_count() // 2
    )
    for idx, batch in tqdm.tqdm(enumerate(dataloader)):
        frame, label, flow, aux_info = batch
        if idx > 10:
            break
        if isinstance(flow, list):
            flow = torch.stack(flow)
        print(f"Frame Shape: {frame.shape}. Type: {frame.dtype}. Range: {frame.min()}, {frame.max()}")
        print(f"Label: {label if isinstance(label, str) else label.shape}")
        print(f"Flow Shape: {flow.shape}. Type: {flow.dtype}. Range: {flow.min()}, {flow.max()}")
        print(f"Flow Mag: {aux_info['flow_mag']}")
        break

    CACHE_TEXT = False
    if CACHE_TEXT:
        import tensorflow_hub as hub

        model = hub.load("https://tfhub.dev/google/universal-sentence-encoder/4")
        text_list = set([x["label"] for x in frame_dataset.data])
        text_list = list(text_list)

        embedding_dict = {}
        for text in tqdm.tqdm(text_list):
            embedding = model([text])
            embedding_dict[text] = embedding
        np.save(
            f"{DATASET_ROOT}/ssv2_{SPLIT}_use_embeddings.npz",
            embedding_dict,
            allow_pickle=True,
        )
