import random

import torch
import torchvision.transforms as v2

from fofpred.dataset import calvin_default_dataset, omnigen2_train_dataset


class CALVINDataset(omnigen2_train_dataset.OmniGen2TrainDataset):
    def __init__(
        self,
        *args,
        split="train",
        data_root=None,
        is_train=True,
        frame_count=1,
        add_first_frame=False,
        filter_categories=False,
        flow_count=1,
        frame_skip=1,
        viewpoint="third",
        past_drop_rate=0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.split = split
        self.is_train = is_train
        self.data_root = data_root
        self.frame_count = frame_count
        self.add_first_frame = add_first_frame  # Not used.
        self.filter_categories = filter_categories  # Not used.
        self.flow_count = flow_count
        self.frame_skip = frame_skip
        self.viewpoint = viewpoint
        self.past_drop_rate = past_drop_rate

        self._calvin_dataset = self._set_dataset()
        self.data = self._calvin_dataset.episode_lookup

    def _collect_annotations(self, config):
        return None

    def _set_dataset(self):
        if self.data_root is None:
            DATASET_ROOT = "/fsx/sfr/data/kanchana/calvin/task_ABCD_D"
        else:
            DATASET_ROOT = self.data_root

        SPLIT = "training" if self.split in ["train", "training"] else "validation"

        frame_transform = v2.Compose(
            [
                v2.Resize((128, 128)),
                v2.ToTensor(),
            ]
        )

        NO_LANG_STRING = "Complete the robotic task."

        frame_count = self.frame_count + self.flow_count
        dataset = calvin_default_dataset.CALVINDefaultDataset(
            datasets_dir=DATASET_ROOT,
            split=SPLIT,
            window_size=frame_count,
            skip_frames=self.frame_skip,
            save_format="npz",
            with_lang=True,
            frame_transform=frame_transform,
            observation_keys=["rgb_static", "rgb_gripper"],
            naming_pattern=(("episode_", ""), 7),
            no_lang_string=NO_LANG_STRING,
        )

        return dataset

    def process_item(self, data_item):
        frames_static = data_item["rgb_static"]
        frames_gripper = data_item["rgb_gripper"]
        label = data_item["language"]

        if self.past_drop_rate > 0.0:
            past_drop_rate = random.random() < self.past_drop_rate
        else:
            past_drop_rate = False

        input_images = torch.cat([frames_static[: self.frame_count], frames_gripper[: self.frame_count]], dim=-1)
        output_images = torch.cat(
            [frames_static[self.frame_count - 1 :], frames_gripper[self.frame_count - 1 :]], dim=0
        )

        if past_drop_rate and self.frame_count == 2:
            input_images[0] = torch.zeros_like(input_images[0])

        drop_prompt = random.random() < self.prompt_dropout_prob

        if drop_prompt:
            instruction = self.apply_chat_template("", self.SYSTEM_PROMPT_DROP)
        else:
            instruction = self.apply_chat_template(label, self.SYSTEM_PROMPT)

        max_input_pixels = (
            self.max_input_pixels[0] if isinstance(self.max_input_pixels, list) else self.max_input_pixels
        )

        if self.is_train:
            input_images = [
                self.image_processor.preprocess(
                    frame,
                    max_pixels=max_input_pixels,
                    max_side_length=self.max_side_length,
                )
                for frame in input_images
            ]

            assert len(input_images) <= 3, f"Only 3 frames supported. Provided: {len(input_images)}"

        data = {
            "task_type": "edit",
            "instruction": instruction,
            "input_images": input_images,
            "output_image": output_images,
        }

        return data

    def __getitem__(self, index):
        max_retries = 12

        current_index = index
        for attempt in range(max_retries):
            try:
                data_item = self._calvin_dataset[current_index]
                return self.process_item(data_item)
            except Exception as e:
                if attempt == max_retries - 1:
                    raise e
                else:
                    # Try a different index for the next attempt
                    current_index = random.randint(0, len(self.data) - 1)
                    continue
