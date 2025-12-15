import glob
import io
import json
import os
from typing import Callable, Optional

import matplotlib.pyplot as plt
import numpy as np
from IPython import display
from PIL import Image


def create_gif_from_frames(pil_frames, duration=100, loop=0):
    """
    Creates an in-memory GIF from a list of PIL Image objects.

    Args:
        pil_frames (list): A list of PIL Image objects.
        duration (int): The duration (in milliseconds) for each frame.
        loop (int): The number of times the GIF should loop (0 for infinite loop).

    Returns:
        io.BytesIO: A BytesIO object containing the GIF data.
    """
    if not pil_frames:
        print("Error: The list of frames is empty.")
        return None

    # Use a BytesIO object as an in-memory file
    buffer = io.BytesIO()

    # Save the frames as a GIF
    # The `save_all=True` argument is crucial for creating a multi-frame GIF
    pil_frames[0].save(buffer, format="GIF", save_all=True, append_images=pil_frames[1:], duration=duration, loop=loop)

    # Reset the buffer's position to the beginning before returning
    buffer.seek(0)
    return buffer


def visualize_actions(episode_actions):
    """
    Visualizes the 7 elements of a list of actions using a line plot.

    Args:
        episode_actions (list of lists): A list where each sublist contains
                                       7 numerical elements representing an action.
    """
    if not episode_actions:
        print("The list of actions is empty. Nothing to visualize.")
        return

    # Define descriptions for the 7 elements
    element_descriptions = [
        "End-Effector Delta X",
        "End-Effector Delta Y",
        "End-Effector Delta Z",
        "End-Effector Pitch (Rotation)",
        "End-Effector Roll (Rotation)",
        "End-Effector Yaw (Rotation)",
        "Gripper State (Open/Close)",
    ]

    # Convert the list of lists into a NumPy array for easier plotting.
    # We transpose it to have one row per element and one column per action.
    actions_array = np.array(episode_actions).T

    # Create the plot
    plt.figure(figsize=(12, 8))

    # Loop through each of the 7 elements and plot its values over time
    for i in range(len(actions_array)):
        plt.plot(actions_array[i], label=element_descriptions[i])

    # Add titles and labels for clarity
    plt.title("Visualization of 7-Element Actions Over Time")
    plt.xlabel("Action Number")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True)
    plt.show()


class CALVINBaseDataset:
    def __init__(
        self,
        dataset_root: str,
        split: str = "train",
        frame_count: int = 6,
        end_repeat: int = 10,
        verbose: bool = False,
        frame_transform: Optional[Callable] = None,
        frame_skip: int = 1,
        viewpoint: str = "third",
    ):
        """
        Initialize the CALVIN dataset loader.

        Args:
            dataset_root (str): Path to the dataset root directory.
            split (str): Split to load: training / validation.
            frame_count (int): Number of consecutive frames to sample.
            end_repeat (int): Number of times to repeat the last frame/action.
            verbose (bool): Whether to print verbose information.
            frame_transform (Optional[Callable]): Transform to apply to frames.
            frame_skip (int): Frame skip factor (1 = consecutive frames, 4 = every 4th frame).
            viewpoint (str): Viewpoint to load: third / first / both.
        """
        self.dataset_root = dataset_root
        self.split = split
        self.episode_dir = f"{dataset_root}/{split}/episodes"
        self.frame_count = frame_count
        self.end_repeat = end_repeat
        self.verbose = verbose
        self.frame_transform = frame_transform
        self.frame_skip = frame_skip
        view_remap = {
            "third": "rgb_static",
            "first": "rgb_gripper",
            "both": "rgb_static",
        }
        self.viewpoint = view_remap[viewpoint]
        self.dual_views = viewpoint == "both"

        self.episode_list = sorted(glob.glob(f"{self.episode_dir}/[0-9][0-9][0-9][0-9][0-9]"))
        self.sample_list = self.process_dataset()

    def process_dataset(self):
        sample_list = []
        episode_list = self.episode_list

        if self.verbose:
            print(f"Processing {len(episode_list)} episodes")

        for episode_dir in episode_list:
            episode_id = os.path.basename(episode_dir)
            episode_frames = sorted(glob.glob(f"{episode_dir}/{self.viewpoint}/*.jpg"))
            episode_metadata = json.load(open(f"{episode_dir}/metadata.json"))

            language_command = episode_metadata["language"].capitalize()
            episode_actions = episode_metadata["actions"]

            episode_frames = episode_frames + episode_frames[-1:] * self.end_repeat * self.frame_skip
            episode_actions = episode_actions + episode_actions[-1:] * self.end_repeat * self.frame_skip

            assert len(episode_frames) == len(episode_actions)

            # Calculate the maximum starting index considering frame skip
            max_start_idx = len(episode_frames) - (self.frame_count * self.frame_skip)

            for i in range(0, max_start_idx, self.frame_skip):
                # Sample frames with skip factor
                sample_frames = episode_frames[i : i + self.frame_count * self.frame_skip : self.frame_skip]
                sample_actions = episode_actions[i : i + self.frame_count * self.frame_skip : self.frame_skip]
                sample = {
                    "frames": sample_frames,
                    "actions": sample_actions,
                    "language_command": language_command,
                    "episode_id": episode_id,
                }

                sample_list.append(sample)

        if self.verbose:
            print(f"Loaded {len(sample_list)} samples")

        return sample_list

    def get_full_episode(self, episode_id):
        episode_id = episode_id % len(self.episode_list)
        episode_dir = self.episode_list[episode_id]
        episode_frames = sorted(glob.glob(f"{episode_dir}/{self.viewpoint}/*.jpg"))
        episode_metadata = json.load(open(f"{episode_dir}/metadata.json"))
        episode_actions = episode_metadata["actions"]
        episode_caption = episode_metadata["language"].capitalize()
        return episode_frames, episode_actions, episode_caption

    def visualize_episode(self, episode_id, resize=None, repeat=0):
        episode_frames, episode_actions, episode_caption = self.get_full_episode(episode_id)
        episode_frames = [Image.open(frame) for frame in episode_frames]
        if repeat > 0:
            episode_frames = episode_frames + episode_frames[-1:] * repeat
        self.visualize_frame_list(episode_frames, resize)

    @staticmethod
    def visualize_frame_list(frame_list, resize=None, duration=100, loop=0):
        if isinstance(resize, tuple):
            frame_list = [frame.resize(resize) for frame in frame_list]
        gif_buffer = create_gif_from_frames(frame_list, duration=duration, loop=loop)
        if gif_buffer:
            display.display(display.Image(data=gif_buffer.getvalue()))
        else:
            print("GIF buffer creation failed.")

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, index):
        datum = self.sample_list[index].copy()
        frames = datum["frames"]
        if self.dual_views:
            first_frames = [x.replace("rgb_static", "rgb_gripper") for x in datum["frames"]]
            first_frames = [Image.open(frame) for frame in first_frames]
            if self.frame_transform is not None:
                first_frames = [self.frame_transform(frame) for frame in first_frames]
            datum["first_frames"] = first_frames

        frames = [Image.open(frame) for frame in frames]
        if self.frame_transform is not None:
            frames = [self.frame_transform(frame) for frame in frames]
        datum["frames"] = frames
        return datum


if __name__ == "__main__":
    dataset_root = "/fsx/sfr/data/kanchana/calvin/format_ABC_D"
    split = "validation"

    dataset = CALVINBaseDataset(dataset_root, split, frame_skip=4, viewpoint="first")

    print(f"Loaded dataset with {len(dataset)} samples")

    sample = dataset[0]
    print(f"Sample: {sample}")

    VISUALIZE = False
    if VISUALIZE:
        # Visualize full episode.
        dataset.visualize_episode(0, resize=(512, 512), repeat=10)

        # Visualize current sample.
        visualize_actions(sample["actions"])
        dataset.visualize_frame_list(sample["frames"], resize=(512, 512))
