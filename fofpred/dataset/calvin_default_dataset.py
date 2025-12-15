"""
Default CALVIN dataset loader that loads episodes directly from original data format.
Based on the official CALVIN DiskDataset implementation.
Works with .npz or .pkl files (one file per frame) without requiring CALVIN library dependencies.
"""

import pickle
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


def load_pkl(filename: Path) -> Dict[str, np.ndarray]:
    """Load a pickle file."""
    with open(filename, "rb") as f:
        return pickle.load(f)


def load_npz(filename: Path) -> Dict[str, np.ndarray]:
    """Load an npz file."""
    return np.load(filename.as_posix())


class CALVINDefaultDataset(Dataset):
    """
    Dataset that loads episodes as individual files from disk (official CALVIN format).

    Supports both language-annotated and non-annotated episodes. Episodes without
    language annotations will have language="" (empty string).

    Args:
        datasets_dir: Path to directory containing the dataset files
        split: Dataset split ('training' or 'validation')
        window_size: Number of consecutive frames to load per sample
        min_window_size: Minimum window size (defaults to window_size)
        max_window_size: Maximum window size (defaults to window_size)
        skip_frames: Skip this amount of windows for language dataset
        save_format: File format in datasets_dir ('pkl' or 'npz')
        with_lang: Whether to include language annotations (always True, loads both types)
        pretrain: Set to True when pretraining (affects language dataset indexing)
        lang_folder: Subdirectory name for language annotations (default: 'lang_annotations')
        frame_transform: Optional transform to apply to frames
        observation_keys: List of observation keys to load (e.g., ['rgb_static', 'rgb_gripper'])
        aux_lang_loss_window: Auxiliary language loss window size
        naming_pattern: Tuple of (prefix, suffix) pattern and number of digits
    """

    def __init__(
        self,
        datasets_dir: str,
        split: str = "training",
        window_size: int = 1,
        min_window_size: Optional[int] = None,
        max_window_size: Optional[int] = None,
        skip_frames: int = 1,
        save_format: str = "npz",
        with_lang: bool = True,
        pretrain: bool = False,
        lang_folder: str = "lang_annotations",
        frame_transform: Optional[Callable] = None,
        observation_keys: Optional[List[str]] = None,
        aux_lang_loss_window: int = 0,
        naming_pattern: Optional[Tuple[Tuple[str, str], int]] = None,
        no_lang_string: str = "",
    ):
        self.abs_datasets_dir = Path(datasets_dir) / split
        if not self.abs_datasets_dir.exists():
            raise ValueError(f"Dataset directory not found: {self.abs_datasets_dir}")

        self.window_size = window_size
        self.min_window_size = min_window_size if min_window_size is not None else window_size
        self.max_window_size = max_window_size if max_window_size is not None else window_size
        self.skip_frames = skip_frames
        self.save_format = save_format
        self.with_lang = with_lang
        self.pretrain = pretrain
        self.lang_folder = lang_folder
        self.frame_transform = frame_transform
        self.observation_keys = observation_keys if observation_keys is not None else ["rgb_static"]
        self.aux_lang_loss_window = aux_lang_loss_window

        self.load_file = load_pkl if save_format == "pkl" else load_npz
        self.naming_pattern = naming_pattern
        self.naming_pattern, self.n_digits = self.lookup_naming_pattern(save_format)
        self.no_lang_string = no_lang_string
        # Build episode lookup indices (handles both language and non-language episodes)
        self.episode_lookup, self.lang_lookup, self.lang_ann = self._build_file_indices()

    def lookup_naming_pattern(self, save_format: str) -> Tuple[Tuple[str, str], int]:
        """Determine the naming pattern for episode files."""
        if self.naming_pattern is not None:
            return self.naming_pattern

        files = sorted(list(self.abs_datasets_dir.glob(f"*.{save_format}")))
        if not files:
            raise ValueError(f"No {save_format} files found in {self.abs_datasets_dir}")

        first_file = files[0].stem

        if first_file.isdigit():
            return ("", ""), len(first_file)
        elif "_" in first_file:
            parts = first_file.rsplit("_", 1)
            prefix = parts[0] + "_"
            n_digits = len(parts[1]) if parts[1].isdigit() else len(re.findall(r"\d+", parts[1])[0])
            return (prefix, ""), n_digits
        else:
            match = re.search(r"(\d+)", first_file)
            if match:
                return (first_file[: match.start()], first_file[match.end() :]), len(match.group(1))
            raise ValueError(f"Cannot determine naming pattern from: {first_file}")

    def _get_episode_name(self, file_idx: int) -> Path:
        """Convert file idx to file path."""
        prefix, suffix = self.naming_pattern
        ext = f".{self.save_format}"
        filename = f"{prefix}{file_idx:0{self.n_digits}d}{suffix}{ext}"
        return self.abs_datasets_dir / filename

    def _build_file_indices(self) -> Tuple[np.ndarray, List, Optional[Any]]:
        """Build episode lookup indices, handling both language and non-language episodes."""
        # Always load all episodes from ep_start_end_ids.npy
        ep_start_end_path = self.abs_datasets_dir / "ep_start_end_ids.npy"
        if not ep_start_end_path.exists():
            raise FileNotFoundError(f"ep_start_end_ids.npy not found: {ep_start_end_path}")
        ep_start_end_ids = np.load(ep_start_end_path)

        # Try to load language annotations if with_lang is True
        lang_ann = None
        lang_indices = None
        if self.with_lang:
            lang_paths = [
                self.abs_datasets_dir / self.lang_folder / "auto_lang_ann.npy",
                self.abs_datasets_dir / "auto_lang_ann.npy",
            ]

            lang_data = None
            for lang_path in lang_paths:
                if lang_path.exists():
                    lang_data = np.load(lang_path, allow_pickle=True).item()
                    break

            if lang_data is not None:
                self.lang_data = lang_data
                lang_ann = lang_data["language"]["ann"]
                lang_indices = lang_data["info"]["indx"]

        # Build lookup indices
        episode_lookup = []
        lang_lookup = []
        self.lang_indices = lang_indices
        self.ep_start_end_ids = ep_start_end_ids

        # Preprocess lang_indices for efficient lookup
        # Sort by start index first, then by end index (descending) to prioritize larger intervals
        if lang_indices is not None:
            sorted_data = sorted(
                [(int(start), int(end), idx) for idx, (start, end) in enumerate(lang_indices)],
                key=lambda x: (x[0], -x[1]),  # Sort by start, then by end (descending)
            )
            # Extract into numpy arrays for faster binary search and access
            self._sorted_lang_starts = np.array([x[0] for x in sorted_data], dtype=np.int64)
            self._sorted_lang_ends = np.array([x[1] for x in sorted_data], dtype=np.int64)
            self._sorted_lang_idxs = np.array([x[2] for x in sorted_data], dtype=np.int64)
        else:
            self._sorted_lang_starts = None
            self._sorted_lang_ends = None
            self._sorted_lang_idxs = None

        for i, (start_idx, end_idx) in enumerate(ep_start_end_ids):
            if self.pretrain:
                start_idx = max(start_idx, end_idx + 1 - self.min_window_size - self.aux_lang_loss_window)

            if end_idx < self.max_window_size:
                continue

            cnt = 0
            for idx in range(start_idx, end_idx + 1 - self.min_window_size):
                if cnt % self.skip_frames == 0:
                    # Check if this window has a language annotation
                    window_start = idx
                    window_end = idx + self.window_size - 1
                    lang_idx_for_window = None
                    if lang_indices is not None:
                        lang_idx_for_window = self._find_matching_lang_episode(window_start, window_end)

                    episode_lookup.append(idx)
                    lang_lookup.append(lang_idx_for_window)
                cnt += 1

        return np.array(episode_lookup), lang_lookup, lang_ann

    def _find_matching_lang_episode(self, start_idx: int, end_idx: int) -> Optional[int]:
        """
        Find matching language annotation episode for given episode boundaries.
        Checks if episode is contained within language episode.
        Uses numpy searchsorted for fast binary search on preprocessed sorted intervals.

        Args:
            start_idx: Episode start index
            end_idx: Episode end index

        Returns:
            Language annotation index if match found, None otherwise
        """
        if self._sorted_lang_starts is None or len(self._sorted_lang_starts) == 0:
            return None

        # Use numpy searchsorted for faster binary search (faster than bisect for numpy arrays)
        # searchsorted finds the insertion point, so all indices < pos have lang_start <= start_idx
        pos = np.searchsorted(self._sorted_lang_starts, start_idx, side="right")

        if pos == 0:
            return None

        # Use vectorized numpy operations for faster checking
        # Since we sorted by (start, -end), intervals with larger end indices come first
        # Check all candidates at once using boolean indexing
        candidate_ends = self._sorted_lang_ends[:pos]
        valid_mask = candidate_ends >= end_idx

        if np.any(valid_mask):
            # Return the first match (which has the largest end index due to sorting)
            first_match_idx = np.argmax(valid_mask)
            return int(self._sorted_lang_idxs[first_match_idx])

        return None

    def _load_episode(self, idx: int) -> Dict[str, np.ndarray]:
        """Load consecutive frames and combine into episode dict."""
        file_idx = self.episode_lookup[idx]
        episodes = [
            self.load_file(self._get_episode_name(fidx)) for fidx in range(file_idx, file_idx + self.window_size)
        ]

        # Stack observations by key
        episode = {}
        for key in self.observation_keys:
            if key in episodes[0]:
                episode[key] = np.stack([ep[key] for ep in episodes])

        # Include common keys
        for key in ["actions", "states", "robot_obs", "scene_obs"]:
            if key in episodes[0]:
                episode[key] = np.stack([ep[key] for ep in episodes])

        # Add language annotation
        if self.with_lang:
            lang_idx = self.lang_lookup[idx] if self.lang_lookup else None
            if lang_idx is not None and self.lang_ann is not None:
                try:
                    episode["language"] = self.lang_ann[lang_idx]
                except (IndexError, KeyError, TypeError) as e:
                    print(f"Error loading language annotation: {e} for episode {idx}")
                    episode["language"] = self.no_lang_string
            else:
                episode["language"] = self.no_lang_string

        return episode

    def __len__(self) -> int:
        return len(self.episode_lookup)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a sample from the dataset."""
        episode = self._load_episode(idx)

        # Apply transforms to images
        if self.frame_transform is not None:
            for key in self.observation_keys:
                if key in episode:
                    frames = []
                    for frame in episode[key]:
                        if isinstance(frame, np.ndarray):
                            if frame.dtype != np.uint8:
                                frame = (frame * 255).astype(np.uint8) if frame.max() <= 1.0 else frame.astype(np.uint8)
                            frame = Image.fromarray(frame)
                        frames.append(self.frame_transform(frame))
                    episode[key] = torch.stack(frames) if isinstance(frames[0], torch.Tensor) else frames

        # Convert numpy arrays to torch tensors
        for key in ["actions", "states", "robot_obs", "scene_obs"]:
            if key in episode and isinstance(episode[key], np.ndarray):
                episode[key] = torch.from_numpy(episode[key]).float()

        return episode


if __name__ == "__main__":
    import torchvision.transforms as transforms

    dataset_root = "/fsx/sfr/data/kanchana/calvin/task_ABCD_D"
    split = ["training", "validation"][0]

    # Define transforms
    frame_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ]
    )

    st = time.time()
    # Create dataset
    dataset = CALVINDefaultDataset(
        datasets_dir=dataset_root,
        split=split,
        window_size=6,
        skip_frames=20,
        save_format="npz",
        with_lang=True,
        frame_transform=frame_transform,
        observation_keys=["rgb_static", "rgb_gripper"],
        naming_pattern=(("episode_", ""), 7),
    )
    print(f"Time taken to create dataset: {time.time() - st} seconds")

    print(f"Loaded dataset with {len(dataset)} samples")

    # Get a sample
    sample = dataset[82]
    print(f"\nSample keys: {list(sample.keys())}")
    for key, value in sample.items():
        if isinstance(value, (torch.Tensor, np.ndarray)):
            print(f"  {key}: shape={value.shape}, dtype={value.dtype}")
        else:
            print(f"  {key}: {type(value).__name__} = {value}")

    RUN_TIME = False
    if RUN_TIME:
        st = time.time()
        for idx in range(100):
            sample = dataset[idx]
        print(f"Average time to load sample: {(time.time() - st) / 100} seconds")

    def convert_to_pil_frames(frames):
        """Convert tensor or numpy frames to list of PIL Images."""
        if isinstance(frames, torch.Tensor):
            frames_np = frames.permute(0, 2, 3, 1).numpy()  # (T, H, W, C)
            if frames_np.max() <= 1.0:
                frames_np = (frames_np * 255).astype(np.uint8)
            else:
                frames_np = frames_np.astype(np.uint8)
            return [Image.fromarray(frame) for frame in frames_np]
        else:
            return [Image.fromarray(frame) for frame in frames]

    def get_vis_frames(sample):
        static_frames = convert_to_pil_frames(sample["rgb_static"])
        gripper_frames = convert_to_pil_frames(sample["rgb_gripper"])
        num_frames = min(len(static_frames), len(gripper_frames))
        concatenated_frames = []
        for i in range(num_frames):
            concatenated = Image.new("RGB", (static_frames[i].width + gripper_frames[i].width, static_frames[i].height))
            concatenated.paste(static_frames[i], (0, 0))
            concatenated.paste(gripper_frames[i], (static_frames[i].width, 0))
            concatenated_frames.append(concatenated)
        return concatenated_frames

    VISUALIZE = False
    if VISUALIZE:
        from fofpred.dataset import calvin_base

        VIS_SIZE = 256
        concatenated_frames = get_vis_frames(sample)
        calvin_base.CALVINBaseDataset.visualize_frame_list(concatenated_frames, resize=(VIS_SIZE * 2, VIS_SIZE))
