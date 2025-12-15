import random

import torch

from fofpred.dataset import egodex_base, omnigen2_train_dataset


class EgodexDataset(omnigen2_train_dataset.OmniGen2TrainDataset):
    def __init__(
        self,
        *args,
        split="train",
        data_root=None,
        is_train=True,
        frame_count=1,
        flow_count=1,
        frame_skip=1,
        past_drop_rate=0.0,
        resize_frames=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.split = split
        self.is_train = is_train
        self.data_root = data_root
        self.frame_count = frame_count
        self.flow_count = flow_count
        self.frame_skip = frame_skip
        self.past_drop_rate = past_drop_rate
        self.resize_frames = resize_frames

        self._egodex_dataset = self._set_dataset()
        self.data = self._egodex_dataset.sample_list

    def _collect_annotations(self, config):
        return None

    def _set_dataset(self):
        if self.data_root is None:
            DATASET_ROOT = "/fsx/sfr/data/kanchana/egodex"
        else:
            DATASET_ROOT = self.data_root

        frame_count = self.frame_count + self.flow_count
        dataset = egodex_base.EgodexBaseDataset(
            DATASET_ROOT, frame_count=frame_count, frame_skip=self.frame_skip, resize_frames=self.resize_frames
        )

        return dataset

    def process_item(self, data_item):
        frames = data_item["frames"]
        label = data_item["caption"]

        if self.past_drop_rate > 0.0:
            past_drop_rate = random.random() < self.past_drop_rate
        else:
            past_drop_rate = False

        input_images = frames[: self.frame_count]
        output_images = frames[self.frame_count - 1 :]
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

        output_images = [x for x in output_images]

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
                data_item = self._egodex_dataset[current_index]
                return self.process_item(data_item)
            except Exception as e:
                if attempt == max_retries - 1:
                    raise e
                else:
                    # Try a different index for the next attempt
                    current_index = random.randint(0, len(self.data) - 1)
                    continue
