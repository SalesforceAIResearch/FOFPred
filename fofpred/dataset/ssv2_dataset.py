import random

import torch
import torchvision.transforms as v2

from fofpred.dataset import omnigen2_train_dataset
from fofpred.dataset.ssv2 import flow_utils, ssv2_frame_dataset


class SSv2Dataset(omnigen2_train_dataset.OmniGen2TrainDataset):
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
        past_drop_rate=0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.split = split
        self.is_train = is_train
        self.data_root = data_root
        self.frame_count = frame_count
        self.add_first_frame = add_first_frame
        self.filter_categories = filter_categories
        self.flow_count = flow_count
        self.past_drop_rate = past_drop_rate

        self._ssv2_dataset = self._set_dataset()
        self.data = self._ssv2_dataset.frame_data

        # self.SYSTEM_PROMPT = (
        #     "You are a helpful assistant that generates optical flow fields in RGB format based on user instructions."
        # )

    def _collect_annotations(self, config):
        return None

    def _set_dataset(self):
        if self.data_root is None:
            DATASET_ROOT = "/fsx/sfr/data/kanchana/ssv2_dataset"
        else:
            DATASET_ROOT = self.data_root

        SPLIT = "train" if self.split == "train" else "validation"
        flow_mag_thresh = 40

        frame_transform = v2.Compose(
            [
                v2.ConvertImageDtype(torch.float32),  # Converts uint8 [0, 255] to float32 [0.0, 1.0]
            ]
        )
        flow_transform = v2.Compose(
            [
                v2.Lambda(lambda x: x.permute(2, 0, 1)),
                v2.Lambda(lambda x: flow_utils.flow_cart_to_hsv(x, mag_norm=32.0)),  # [0, 1]
            ]
        )

        if self.filter_categories:
            filter_categories = ssv2_frame_dataset.FILTER_CATEGORIES
        else:
            filter_categories = None

        dataset = ssv2_frame_dataset.SSv2FrameDataset(
            flow_mag_thresh=flow_mag_thresh,
            json_path=f"{DATASET_ROOT}/labels/{SPLIT}.json",
            video_dir=f"{DATASET_ROOT}/videos/",
            flow_dir=f"{DATASET_ROOT}/optical_flow/{SPLIT}",
            flow_mag_path=f"{DATASET_ROOT}/optical_flow/{SPLIT}_flow_mag.json",
            frame_transform=frame_transform,
            flow_transform=flow_transform,
            shuffle=self.is_train,
            frame_count=self.frame_count,
            add_first_frame=self.add_first_frame,
            filter_categories=filter_categories,
            flow_count=self.flow_count,
        )

        return dataset

    def process_item(self, data_item):
        frames, label, flow, aux_info = data_item

        drop_prompt = random.random() < self.prompt_dropout_prob

        if drop_prompt:
            instruction = self.apply_chat_template("", self.SYSTEM_PROMPT)
            if isinstance(flow, list):
                flow = [torch.ones_like(x) for x in flow]
            else:
                flow = torch.ones_like(flow)
        else:
            instruction = self.apply_chat_template(label, self.SYSTEM_PROMPT)

        max_input_pixels = (
            self.max_input_pixels[0] if isinstance(self.max_input_pixels, list) else self.max_input_pixels
        )

        input_images = frames
        if self.add_first_frame:
            frame_one = aux_info["frame_one"]
            input_images = [frame_one] + input_images

        if not isinstance(flow, list):
            flow = [flow]

        drop_past_frames = random.random() < self.past_drop_rate
        if drop_past_frames:
            input_images = input_images[-1:]

        if self.is_train:
            input_images = [
                self.image_processor.preprocess(
                    frame,
                    max_pixels=max_input_pixels,
                    max_side_length=self.max_side_length,
                )
                for frame in input_images
            ]

            height, width = input_images[0].shape[-2:]
            flow = [
                self.image_processor.preprocess(
                    x,
                    width=width,
                    height=height,
                    max_pixels=self.max_output_pixels,
                    max_side_length=self.max_side_length,
                )
                for x in flow
            ]
            assert input_images[0].shape[-2:] == flow[0].shape[-2:]

        data = {
            "task_type": "edit",
            "instruction": instruction,
            "input_images": input_images,
            "output_image": flow,
        }

        return data

    def __getitem__(self, index):
        max_retries = 12

        current_index = index
        for attempt in range(max_retries):
            try:
                data_item = self._ssv2_dataset[current_index]
                return self.process_item(data_item)
            except Exception as e:
                if attempt == max_retries - 1:
                    raise e
                else:
                    # Try a different index for the next attempt
                    current_index = random.randint(0, len(self.data) - 1)
                    continue


class SSv2Collator(omnigen2_train_dataset.OmniGen2Collator):
    def __call__(self, batch):
        task_type = [data["task_type"] for data in batch]
        instruction = [data["instruction"] for data in batch]
        input_images = [data["input_images"] for data in batch]
        output_image = [data["output_image"] for data in batch]

        text_inputs = self.tokenizer(
            instruction,
            padding="longest",
            max_length=self.max_token_len,
            truncation=True,
            return_tensors="pt",
        )

        data = {
            "task_type": task_type,
            "text_ids": text_inputs.input_ids,
            "text_mask": text_inputs.attention_mask,
            "input_images": input_images,
            "output_image": output_image,
        }
        return data


class SSv2EvalCollator(omnigen2_train_dataset.OmniGen2Collator):
    def __call__(self, batch):
        task_type = [data["task_type"] for data in batch]
        instruction = [data["instruction"] for data in batch]
        input_images = [data["input_images"] for data in batch]
        output_image = [data["output_image"] for data in batch]

        text_inputs = self.tokenizer(
            instruction,
            padding="longest",
            max_length=self.max_token_len,
            truncation=True,
            return_tensors="pt",
        )

        data = {
            "task_type": task_type,
            "text_ids": text_inputs.input_ids,
            "text_mask": text_inputs.attention_mask,
            "input_images": input_images,
            "output_image": output_image,
            "instruction": instruction,
        }
        return data
