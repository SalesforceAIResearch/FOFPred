import argparse
import os
from typing import List, Optional, Tuple

import gradio as gr
import numpy as np
import torch
from accelerate import Accelerator
from diffusers import AutoencoderKL
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
from PIL import Image
from torchvision.transforms.functional import to_tensor
from transformers import Qwen2_5_VLForConditionalGeneration, Qwen2_5_VLProcessor

from fofpred.dataset.ssv2 import flow_utils
from fofpred.models.transformers import OmniGen2Transformer3DModel
from fofpred.pipelines.fofpred.pipeline_fofpred import FOFPredPipeline
from fofpred.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from fofpred.utils.img_util import create_collage

NEGATIVE_PROMPT = ""
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
HF_MODEL_PATH = "Salesforce/FOFPred"
pipeline = None
accelerator = None


def visualize_flow_cotracker_style(
    start_image: Image.Image,
    flows: List[np.ndarray],
    grid_step: int = 16,
    arrow_scale: float = 1.0,
    min_flow_magnitude: float = 2.0,
    colors: Optional[List[Tuple[int, int, int]]] = None,
) -> Image.Image:
    """
    Visualize optical flow in CoTracker3 style: sparse grid of points with arrows
    showing where each point moves over multiple timesteps, with different colors
    for each timestep. Arrows are drawn sequentially (im1->im2, im2->im3, etc.).

    Args:
        start_image: PIL Image of the starting frame
        flows: List of flow arrays, each of shape (H, W, 2) with flow_x and flow_y
               Each flow should be sequential: flows[0] = im1->im2, flows[1] = im2->im3, etc.
        grid_step: Step size for sparse grid sampling. Options: 8, 16, 32 (default: 16)
        arrow_scale: Scale factor for arrow lengths (default: 1.0)
        min_flow_magnitude: Minimum flow magnitude to show arrows (default: 2.0)
        colors: Optional list of RGB colors for each timestep.
                Default: [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)]

    Returns:
        PIL Image with CoTracker3-style visualization
    """
    if len(flows) == 0:
        raise ValueError("At least one flow array must be provided")

    # Default colors: red, green, blue, yellow for 4 timesteps
    if colors is None:
        colors = [
            (255, 0, 0),  # Red for timestep 1
            (0, 255, 0),  # Green for timestep 2
            (0, 0, 255),  # Blue for timestep 3
            (255, 255, 0),  # Yellow for timestep 4
        ]

    # Ensure we have enough colors and normalize to [0, 1] for matplotlib
    normalized_colors = []
    for i in range(len(flows)):
        color = colors[i % len(colors)]
        normalized_colors.append(tuple(c / 255.0 for c in color))

    # Convert PIL image to numpy array
    img_array = np.array(start_image)
    H, W = img_array.shape[:2]

    # Verify all flows have the same shape as the image
    for i, flow in enumerate(flows):
        if flow.shape[:2] != (H, W):
            raise ValueError(
                f"Flow {i} shape {flow.shape[:2]} doesn't match image shape {(H, W)}"
            )
        if flow.shape[2] != 2:
            raise ValueError(
                f"Flow {i} must have 2 channels (flow_x, flow_y), got {flow.shape[2]}"
            )

    # Create sparse grid of points (vectorized)
    y_grid, x_grid = np.mgrid[
        grid_step // 2 : H : grid_step, grid_step // 2 : W : grid_step
    ]

    # Initialize current positions for all points (vectorized tracking)
    x_current = x_grid.flatten().astype(np.float32)
    y_current = y_grid.flatten().astype(np.float32)

    # Clamp starting coordinates
    x_current = np.clip(x_current, 0, W - 1)
    y_current = np.clip(y_current, 0, H - 1)

    # Create matplotlib figure
    fig = Figure(figsize=(12, 12 * H / W))
    canvas = FigureCanvas(fig)
    ax = fig.add_axes([0, 0, 1, 1])  # Full figure, no subplot margins
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)  # Flip y-axis to match image coordinates
    ax.set_aspect("equal")
    ax.axis("off")

    # Display the base image
    ax.imshow(img_array)

    # Process each flow timestep
    for flow_idx, flow in enumerate(flows):
        # Get integer coordinates for flow sampling (vectorized)
        x_int = np.clip(np.round(x_current).astype(np.int32), 0, W - 1)
        y_int = np.clip(np.round(y_current).astype(np.int32), 0, H - 1)

        # Sample flow vectors for all points at once (vectorized)
        flow_x = flow[y_int, x_int, 0]
        flow_y = flow[y_int, x_int, 1]

        # Calculate end positions (vectorized)
        x_end = x_current + flow_x * arrow_scale
        y_end = y_current + flow_y * arrow_scale

        # Pre-filter: calculate magnitudes and create mask (vectorized)
        magnitudes = np.sqrt(flow_x**2 + flow_y**2)
        valid_mask = magnitudes >= min_flow_magnitude

        # Draw all valid arrows at once using quiver (vectorized)
        if np.any(valid_mask):
            ax.quiver(
                x_current[valid_mask],
                y_current[valid_mask],
                (flow_x * arrow_scale)[valid_mask],
                (flow_y * arrow_scale)[valid_mask],
                color=normalized_colors[flow_idx],
                angles="xy",
                scale_units="xy",
                scale=1,
                width=0.003,
                headwidth=4,
                headlength=5,
                headaxislength=4.5,
                alpha=0.8,
            )

        # Update all positions for next flow (vectorized)
        x_current = x_end
        y_current = y_end

    # Render to PIL
    canvas.draw()
    buf = canvas.buffer_rgba()
    pil_image = Image.frombuffer(
        "RGBA", canvas.get_width_height(), buf, "raw", "RGBA", 0, 1
    )
    return pil_image.convert("RGB")


def load_pipeline(accelerator, weight_dtype, args):
    # Load individual components from HuggingFace without trusting remote code
    # This uses only the weights while relying on local pipeline code
    transformer = OmniGen2Transformer3DModel.from_pretrained(
        HF_MODEL_PATH, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    vae = AutoencoderKL.from_pretrained(
        HF_MODEL_PATH, subfolder="vae", torch_dtype=torch.bfloat16
    )
    # Use local scheduler (has custom set_timesteps with num_tokens support)
    scheduler = FlowMatchEulerDiscreteScheduler()
    mllm = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        HF_MODEL_PATH, subfolder="mllm", torch_dtype=torch.bfloat16
    )
    processor = Qwen2_5_VLProcessor.from_pretrained(
        HF_MODEL_PATH, subfolder="processor"
    )

    # Create pipeline using local FOFPredPipeline class
    pipeline = FOFPredPipeline(
        transformer=transformer,
        vae=vae,
        scheduler=scheduler,
        mllm=mllm,
        processor=processor,
    )

    if args.enable_sequential_cpu_offload:
        pipeline.enable_sequential_cpu_offload()
    elif args.enable_model_cpu_offload:
        pipeline.enable_model_cpu_offload()
    else:
        pipeline = pipeline.to(accelerator.device)
    return pipeline


def run(
    instruction,
    num_inference_steps,
    image_input_1,
    seed_input,
    grid_step,
    progress=gr.Progress(),
):
    input_images = [image_input_1] if image_input_1 is not None else None

    generator = torch.Generator(device=accelerator.device).manual_seed(seed_input)

    def progress_callback(cur_step, timesteps):
        frac = (cur_step + 1) / float(timesteps)
        progress(frac)

    pipeline.scheduler = FlowMatchEulerDiscreteScheduler()

    results = pipeline(
        prompt=instruction,
        input_images=input_images,
        width=256,
        height=256,
        max_input_image_side_length=512,
        max_pixels=65536,
        num_inference_steps=num_inference_steps,
        max_sequence_length=1024,
        text_guidance_scale=5.0,
        image_guidance_scale=2.0,
        cfg_range=(0.0, 1.0),
        negative_prompt=NEGATIVE_PROMPT,
        num_images_per_prompt=4,
        generator=generator,
        output_type="pt",
        step_func=progress_callback,
        frame_count=4,
    )

    progress(1.0)

    raw_arrays = results.images  # [B, F, C, H, W]
    vis_pred_flow = []
    for sample in raw_arrays:
        pil_images = pipeline.image_processor.pt_to_numpy(sample)
        pil_images = pipeline.image_processor.numpy_to_pil(pil_images)

        nw, nh = pil_images[0].size
        resized_input_image = pipeline.image_processor.resize(
            input_images[0], nh, nw, resize_mode="default"
        )  # PIL
        gen_flow = flow_utils.flow_hsv_to_cart(sample, mag_norm=32.0)  # [F, H, W, 2]
        gen_flow = pipeline.image_processor.pt_to_numpy(gen_flow)

        cotracker_vis = visualize_flow_cotracker_style(
            resized_input_image,
            gen_flow,
            grid_step=grid_step,
            arrow_scale=1.0,
            min_flow_magnitude=2.0,
        )
        vis_pred_flow.append(cotracker_vis)

    pil_images = pipeline.image_processor.pt_to_numpy(raw_arrays[0])
    pil_images = pipeline.image_processor.numpy_to_pil(pil_images)
    vis_images = [to_tensor(image) * 2 - 1 for image in pil_images]
    output_image = create_collage(vis_images)

    vis_flow = [to_tensor(image.convert("RGB")) * 2 - 1 for image in vis_pred_flow]
    vis_flow = create_collage(vis_flow)

    alpha_factor = 0.5  # 50% transparency
    blended_pred_flow = [
        Image.blend(resized_input_image, i, alpha_factor) for i in pil_images
    ]
    blended_flow = [
        to_tensor(image.convert("RGB")) * 2 - 1 for image in blended_pred_flow
    ]
    blended_flow = create_collage(blended_flow)

    return output_image, vis_flow, blended_flow


def get_example():
    cases = [
        [
            "Moving the water bottle from right to left.",
            1,
            os.path.join(ROOT_DIR, "example_images/small_office.jpeg"),
            -1,
            16,
        ],
        [
            "Lifting the water bottle up.",
            1,
            os.path.join(ROOT_DIR, "example_images/small_office.jpeg"),
            -1,
            16,
        ],
        [
            "Pushing the bowl from left to right.",
            1,
            os.path.join(ROOT_DIR, "example_images/push_bowl.png"),
            -1,
            16,
        ],
        [
            "Pulling the bowl from right to left.",
            1,
            os.path.join(ROOT_DIR, "example_images/push_bowl.png"),
            -1,
            16,
        ],
    ]
    return cases


def run_for_examples(
    instruction,
    num_inference_steps,
    image_input_1,
    seed_input,
    grid_step,
):
    return run(
        instruction,
        num_inference_steps,
        image_input_1,
        seed_input,
        grid_step,
    )


description = """
### Refer to examples for how to use the tool.
- Use English: only English prompts supported.
- Refresh page to clear filled & generated fields.
"""

article = """TBA"""


def main(args):
    # Gradio
    with gr.Blocks() as demo:
        gr.Markdown("# FOFPred: Language-Driven Future Optical Flow Prediction")
        gr.Markdown(description)
        with gr.Row():
            with gr.Column():
                # text prompt
                instruction = gr.Textbox(
                    label="Enter your prompt. Describe desired actions similar to examples.",
                    placeholder="Type your prompt here...",
                )

                # input image
                image_input_1 = gr.Image(label="First Image", type="pil")

                generate_button = gr.Button("Generate Image")

                num_inference_steps = gr.Slider(
                    label="Inference Steps", minimum=1, maximum=50, value=1, step=1
                )
                seed_input = gr.Slider(
                    label="Global Seed", minimum=-1, maximum=100, value=-1, step=1
                )
                grid_step = gr.Slider(
                    label="Arrow Visualization Grid Step",
                    minimum=8,
                    maximum=32,
                    value=16,
                    step=8,
                )

            with gr.Column():
                with gr.Column():
                    flow_overlay = gr.Image(
                        label="Arrow Visualization (4 different seeds)"
                    )
                    output_image = gr.Image(label="Exact Model Output (seed 1)")
                    flow_blended = gr.Image(label="Output Alpha Blend (seed 1)")

        global accelerator
        global pipeline

        bf16 = True
        accelerator = Accelerator(mixed_precision="bf16" if bf16 else "no")
        weight_dtype = torch.bfloat16 if bf16 else torch.float32

        pipeline = load_pipeline(accelerator, weight_dtype, args)

        # click
        generate_button.click(
            run,
            inputs=[
                instruction,
                num_inference_steps,
                image_input_1,
                seed_input,
                grid_step,
            ],
            outputs=[output_image, flow_overlay, flow_blended],
        )

        gr.Examples(
            examples=get_example(),
            fn=run_for_examples,
            inputs=[
                instruction,
                num_inference_steps,
                image_input_1,
                seed_input,
                grid_step,
            ],
            outputs=output_image,
        )

        # gr.Markdown(article)
    # launch
    demo.launch(share=args.share, server_port=args.port, allowed_paths=[ROOT_DIR])


def parse_args():
    parser = argparse.ArgumentParser(description="Run the OmniGen2")
    parser.add_argument("--share", action="store_true", help="Share the Gradio app")
    parser.add_argument(
        "--port", type=int, default=7860, help="Port to use for the Gradio app"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="OmniGen2/OmniGen2",
        help="Path or HuggingFace name of the model to load.",
    )
    parser.add_argument(
        "--enable_model_cpu_offload",
        action="store_true",
        help="Enable model CPU offload.",
    )
    parser.add_argument(
        "--enable_sequential_cpu_offload",
        action="store_true",
        help="Enable sequential CPU offload.",
    )
    parser.add_argument(
        "--transformer_path",
        type=str,
        default="pretrained_models/ft_023/transformer",
        help="Path to transformer checkpoint.",
    )
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
