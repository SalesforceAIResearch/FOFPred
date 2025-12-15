import io

import cv2
import kornia
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
from PIL import Image


class FlowNormalizer:
    def __init__(self, height, width):
        """
        Initialize the FlowNormalizer with the dimensions of the flow.

        Args:
            height (int): The height (H) of the flow.
            width (int): The width (W) of the flow.
        """
        self.height = height
        self.width = width

    def normalize(self, flow):
        """
        Normalize the flow tensor to the range [0, 1].

        Args:
            flow (numpy.ndarray): The flow tensor of shape (B, H, W, 2).

        Returns:
            numpy.ndarray: The normalized flow tensor of the same shape.
        """
        normalized_flow = np.zeros_like(flow, dtype=np.float32)
        # Normalize channel 0 (height)
        normalized_flow[..., 0] = (flow[..., 0] + self.height) / (2 * self.height)
        # Normalize channel 1 (width)
        normalized_flow[..., 1] = (flow[..., 1] + self.width) / (2 * self.width)
        return normalized_flow

    def unnormalize(self, normalized_flow):
        """
        Unnormalize the flow tensor from the range [0, 1] back to the original range.

        Args:
            normalized_flow (numpy.ndarray): The normalized flow tensor of shape (B, H, W, 2).

        Returns:
            numpy.ndarray: The unnormalized flow tensor of the same shape.
        """
        flow = np.zeros_like(normalized_flow, dtype=np.float32)
        # Unnormalize channel 0 (height)
        flow[..., 0] = (normalized_flow[..., 0] * 2 * self.height) - self.height
        # Unnormalize channel 1 (width)
        flow[..., 1] = (normalized_flow[..., 1] * 2 * self.width) - self.width
        return flow


def adaptive_normalize(flow, sf_x=20, sf_y=20, no_clamp=True):
    """
    Normalize the flow to the range [-1, 1]. Flow values higher than sf_x and sf_y are mapped beyond [-1,1] range.
    Args:
        flow: (B, C, H, W)
        sf_x: float
        sf_y: float
        no_clamp: bool
    Returns:
        flow_norm: (B, C, H, W)
    """
    assert flow.ndim == 4, "Set the shape of the flow input as (B, C, H, W)"
    assert sf_x is not None and sf_y is not None
    _, _, h, w = flow.shape

    max_clip_x = 1
    max_clip_y = 1

    flow_norm = flow.detach().clone()
    flow_x = flow[:, 0].detach().clone()
    flow_y = flow[:, 1].detach().clone()

    flow_x_norm = torch.sign(flow_x) * torch.sqrt(torch.abs(flow_x) / sf_x + 1e-7)
    flow_y_norm = torch.sign(flow_y) * torch.sqrt(torch.abs(flow_y) / sf_y + 1e-7)

    if no_clamp:
        flow_norm[:, 0] = flow_x_norm
        flow_norm[:, 1] = flow_y_norm
    else:
        flow_norm[:, 0] = torch.clamp(flow_x_norm, min=-max_clip_x, max=max_clip_x)
        flow_norm[:, 1] = torch.clamp(flow_y_norm, min=-max_clip_y, max=max_clip_y)

    return flow_norm


def adaptive_normalize_single(flow, sf_x=20, sf_y=20, no_clamp=True):
    """
    Normalize the flow to the range [-1, 1]. Flow values higher than sf_x and sf_y are mapped beyond [-1,1] range.
    Args:
        flow: (C, H, W)
        sf_x: float
        sf_y: float
        no_clamp: bool
    Returns:
        flow_norm: (C, H, W)
    """
    assert flow.ndim == 3, "Set the shape of the flow input as (C, H, W)"
    assert sf_x is not None and sf_y is not None
    _, h, w = flow.shape

    max_clip_x = 1
    max_clip_y = 1

    flow_norm = flow
    flow_x = flow[0]
    flow_y = flow[1]

    flow_x_norm = torch.sign(flow_x) * torch.sqrt(torch.abs(flow_x) / sf_x + 1e-7)
    flow_y_norm = torch.sign(flow_y) * torch.sqrt(torch.abs(flow_y) / sf_y + 1e-7)

    if no_clamp:
        flow_norm[0] = flow_x_norm
        flow_norm[1] = flow_y_norm
    else:
        flow_norm[0] = torch.clamp(flow_x_norm, min=-max_clip_x, max=max_clip_x)
        flow_norm[1] = torch.clamp(flow_y_norm, min=-max_clip_y, max=max_clip_y)

    return flow_norm


def adaptive_unnormalize(flow, sf_x=20, sf_y=20):
    # x: BCHW, optical flow
    assert flow.ndim == 4, "Set the shape of the flow input as (B, C, H, W)"
    assert sf_x is not None and sf_y is not None

    flow_orig = flow.detach().clone()
    flow_x = flow[:, 0].detach().clone()
    flow_y = flow[:, 1].detach().clone()

    flow_orig[:, 0] = torch.sign(flow_x) * sf_x * (flow_x**2 - 1e-7)
    flow_orig[:, 1] = torch.sign(flow_y) * sf_y * (flow_y**2 - 1e-7)

    return flow_orig


def flow_cart_to_polar(flow, mag_norm=64.0):
    if len(flow.shape) == 3:  # Input is [2, H, W]
        fx, fy = flow[0], flow[1]
    elif len(flow.shape) == 4:  # Input is [B, 2, H, W]
        fx, fy = flow[:, 0], flow[:, 1]
    else:
        raise ValueError("Unsupported input shape. Expected 3 or 4 dimensions.")
    magnitude = torch.sqrt(fx**2 + fy**2) / mag_norm  # Normalize magnitude to [0, 1]
    magnitude = torch.clamp(magnitude, min=0.0, max=1.0)
    angle = torch.arctan2(fy, fx)  # range: [-pi, pi]
    angle = angle + torch.pi  # Shift angle to [0, 2pi]
    return torch.stack([magnitude, angle], axis=0)


def flow_polar_to_cart(magnitude, angle, mag_norm=64.0):
    angle_rad = angle - torch.pi
    fx = magnitude * torch.cos(angle_rad) * mag_norm
    fy = magnitude * torch.sin(angle_rad) * mag_norm
    if len(magnitude.shape) == 2:  # no batch dimension
        return torch.stack([fx, fy], axis=0)
    else:  # len == 3
        return torch.stack([fx, fy], axis=1)


def flow_cart_to_hsv(flow, mag_norm=64.0):
    polar = flow_cart_to_polar(flow, mag_norm=mag_norm)

    if len(flow.shape) == 4:  # Input is [B, 2, H, W]
        bs = flow.shape[0]
        hsv = torch.zeros((bs, 3, flow.shape[2], flow.shape[3]), dtype=flow.dtype, device=flow.device)
        hsv[:, 0] = (polar[1]).to(flow.dtype)  # Angle as Hue
        hsv[:, 1] = (polar[0]).to(flow.dtype)  # Mag as Saturation
        hsv[:, 2] = (polar[0] + (1 - polar[0])).to(flow.dtype)  # Third channel
    else:
        hsv = torch.zeros((3, flow.shape[1], flow.shape[2]), dtype=flow.dtype)
        hsv[0] = (polar[1]).to(flow.dtype)  # Angle as Hue
        hsv[1] = (polar[0]).to(flow.dtype)  # Mag as Saturation
        hsv[2] = (polar[0] + (1 - polar[0])).to(flow.dtype)  # Third channel

    rgb = kornia.color.hsv.hsv_to_rgb(hsv)
    return rgb


def flow_hsv_to_cart(rgb_array, mag_norm=64.0):
    hsv_array = kornia.color.hsv.rgb_to_hsv(rgb_array)
    if len(hsv_array.shape) == 3:  # no batch dimension
        angle = hsv_array[0]
        mag = hsv_array[1]
    else:  # len == 4
        angle = hsv_array[:, 0]
        mag = hsv_array[:, 1]
    flow_cart = flow_polar_to_cart(mag, angle, mag_norm=mag_norm)
    return flow_cart


def visualize_flow_vectors_as_PIL(image, flow, step=16, title="Optical Flow Vectors"):
    """
    Overlay optical flow vectors on an image.

    Parameters:
        image (numpy.ndarray): Input image (H, W, 3).
        flow (numpy.ndarray): Optical flow array (H, W, 2).
        step (int): Sampling step for displaying flow vectors.

    Returns:
        PIL.Image.Image: Visualization as a PIL image.
    """

    h, w = flow.shape[:2]
    y, x = np.mgrid[step // 2 : h : step, step // 2 : w : step].astype(np.int32)
    fx, fy = flow[y, x].T
    fx, fy = fx.T, fy.T

    # Create a matplotlib figure
    fig = Figure(figsize=(10, 10.5 * h / w))
    canvas = FigureCanvas(fig)
    ax = fig.add_subplot(111)

    # Overlay flow vectors
    ax.imshow(image)
    ax.quiver(x, y, fx, fy, color="red", angles="xy", scale_units="xy", scale=1, width=0.002)
    ax.set_title(title)
    ax.axis("off")
    fig.tight_layout()

    # Render the figure to a PIL image
    canvas.draw()
    buf = canvas.buffer_rgba()
    pil_image = Image.frombuffer("RGBA", canvas.get_width_height(), buf, "raw", "RGBA", 0, 1)

    return pil_image


def visualize_flow_vectors(image, flow, step=16, save_path=None, title="Optical Flow Vectors"):
    """
    Overlay optical flow vectors on an image.

    Parameters:
        image (numpy.ndarray): Input image (H, W, 3).
        flow (numpy.ndarray): Optical flow array (H, W, 2).
        step (int): Sampling step for displaying flow vectors.

    Returns:
        None (displays the visualization).
    """
    h, w = flow.shape[:2]
    y, x = np.mgrid[step // 2 : h : step, step // 2 : w : step].astype(np.int32)
    fx, fy = flow[x, y].T

    # Overlay flow vectors
    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    plt.quiver(x, y, fx, fy, color="red", angles="xy", scale_units="xy", scale=1, width=0.002)
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    if save_path is not None:
        plt.savefig(save_path)
    else:
        plt.show()


def visualize_multiple_flow_vectors_as_PIL(image, flows, step=16, title="Optical Flow Vectors (Future Steps)"):
    """
    Overlay multiple optical flow vectors on an image for several future steps.

    Parameters:
        image (numpy.ndarray): Input image (H, W, 3).
        flows (numpy.ndarray): Optical flow array (T, H, W, 2), where T is the number of steps.
        step (int): Sampling step for displaying flow vectors.

    Returns:
        PIL.Image.Image: Visualization as a PIL image.
    """
    T, H, W, _ = flows.shape
    y, x = np.mgrid[step // 2 : H : step, step // 2 : W : step].astype(np.int32)

    # Create matplotlib figure
    fig = Figure(figsize=(10, 10))
    canvas = FigureCanvas(fig)
    ax = fig.add_subplot(111)

    ax.imshow(image)
    colors = plt.cm.viridis(np.linspace(0, 1, T))  # Unique color for each step

    for t in range(T):
        fx, fy = flows[t, x, y].T
        ax.quiver(
            x,
            y,
            fx,
            fy,
            color=colors[t],
            angles="xy",
            scale_units="xy",
            scale=1,
            width=0.002,
            alpha=0.8,
            label=f"Step {t + 1}",
        )

    ax.set_title(title)
    ax.axis("off")
    ax.legend(loc="upper right", fontsize="small", frameon=True)
    fig.tight_layout()

    # Render to PIL image
    canvas.draw()
    buf = canvas.buffer_rgba()
    pil_image = Image.frombuffer("RGBA", canvas.get_width_height(), buf, "raw", "RGBA", 0, 1)

    return pil_image


def flow_to_pil_hsv(flow_tensor, saturation=255, gamma=2.0):
    """
    Convert a flow field (C=2, H, W) torch.Tensor to a color image using PIL.
    Returns a PIL RGB Image.
    """
    if flow_tensor.shape[0] != 2:
        raise ValueError("Expected flow tensor shape (2, H, W)")

    if isinstance(flow_tensor, np.ndarray):
        flow = flow_tensor
    else:
        flow = flow_tensor.detach().cpu().numpy()
    fx, fy = flow[0], flow[1]
    magnitude = np.sqrt(fx**2 + fy**2)
    angle = np.arctan2(fy, fx)  # range: [-pi, pi]

    # Normalize angle to [0, 1] for hue
    hue = (angle + np.pi) / (2 * np.pi)
    # Normalize magnitude to [0, 1] for value
    max_magnitude = max(np.percentile(magnitude, 99), 5)
    mag_norm = np.clip(magnitude / (max_magnitude + 1e-5), 0, 1)
    mag_norm = np.power(mag_norm, gamma)

    hsv = np.zeros((flow.shape[1], flow.shape[2], 3), dtype=np.uint8)
    hsv[..., 0] = (hue * 255).astype(np.uint8)  # Hue

    hsv[..., 1] = (saturation * mag_norm).astype(np.uint8)
    hsv[..., 2] = (255 * mag_norm + (1 - mag_norm) * 255).astype(np.uint8)

    hsv_image = Image.fromarray(hsv, mode="HSV")
    rgb_image = hsv_image.convert("RGB")
    return rgb_image


def as_gif_in_memory(images: list[Image.Image], duration: int = 100) -> bytes:
    """
    Creates a GIF from a list of Pillow Image objects in memory and returns its bytes.

    Args:
        images: A list of Pillow Image objects to convert into a GIF.
        duration: The duration (in milliseconds) for each frame.

    Returns:
        The bytes representation of the GIF.
    """
    if not images:
        return b""  # Return empty bytes if no images

    byte_arr = io.BytesIO()
    images[0].save(byte_arr, format="GIF", save_all=True, append_images=images[1:], duration=duration, loop=0)
    gif_bytes = byte_arr.getvalue()
    return gif_bytes


def save_flow_png(flow_uv, filename):
    """
    Saves optical flow to a 16-bit PNG file in KITTI format.

    Args:
        flow_uv (np.ndarray): A 2-channel numpy array (H, W, 2)
                              representing the optical flow vectors (u, v).
                              u is flow_x, v is flow_y.
        filename (str): The path to save the PNG file.
    """
    if flow_uv.ndim != 3 or flow_uv.shape[2] != 2:
        raise ValueError("Input flow_uv must be a 3D numpy array with shape (H, W, 2).")

    # The KITTI standard specifies the encoding:
    # flow_x = (R - 2^15) / 128.0
    # flow_y = (G - 2^15) / 128.0
    # Blue channel (B) indicates validity: 1 for valid, 0 for invalid.
    # We assume all pixels are valid for saving.

    # Scale and shift the flow values
    # Add 2^15 (32768) and multiply by 128
    # Ensure values are within the 16-bit unsigned integer range [0, 65535]
    flow_x_encoded = (flow_uv[:, :, 0] * 128.0 + 32768.0).astype(np.uint16)
    flow_y_encoded = (flow_uv[:, :, 1] * 128.0 + 32768.0).astype(np.uint16)

    # Create a 3-channel image for saving (R, G, B)
    # The blue channel is typically used as a validity mask (1 for valid, 0 for invalid)
    # Here, we assume all pixels are valid. If you have a validity mask, you can use it.
    validity_mask = np.ones_like(flow_x_encoded, dtype=np.uint16) * 1  # All valid

    encoded_image = np.zeros((flow_uv.shape[0], flow_uv.shape[1], 3), dtype=np.uint16)
    encoded_image[:, :, 0] = validity_mask  # Blue channel (B) - Validity
    encoded_image[:, :, 1] = flow_y_encoded  # Green channel (G) - Y flow
    encoded_image[:, :, 2] = flow_x_encoded  # Red channel (R) - X flow

    cv2.imwrite(filename, encoded_image)


def read_flow_kitti(filename):
    """
    Reads optical flow from a 16-bit PNG file in KITTI format.

    Args:
        filename (str): The path to the PNG file.

    Returns:
        np.ndarray: A 2-channel numpy array (H, W, 2) representing the
                    optical flow vectors (u, v). Returns None if file cannot be read.
        np.ndarray: A 1-channel numpy array (H, W) representing the
                    validity mask (1 for valid, 0 for invalid).
    """
    encoded_image = cv2.imread(filename, cv2.IMREAD_UNCHANGED)  # Read as is, including 16-bit

    if encoded_image is None:
        print(f"Error: Could not read image {filename}")
        return None, None

    if encoded_image.dtype != np.uint16:
        print(f"Warning: Image {filename} is not 16-bit. It might not be in KITTI flow format.")
        # Attempt to convert if not uint16, but results might be off
        encoded_image = encoded_image.astype(np.uint16)

    # KITTI encoding: B = validity, G = Y flow, R = X flow
    # Extract channels
    validity_mask = encoded_image[:, :, 0]  # Blue channel
    flow_y_encoded = encoded_image[:, :, 1]  # Green channel
    flow_x_encoded = encoded_image[:, :, 2]  # Red channel

    # Decode the flow values
    flow_x = (flow_x_encoded.astype(np.float32) - 32768.0) / 128.0
    flow_y = (flow_y_encoded.astype(np.float32) - 32768.0) / 128.0

    # Combine into a 2-channel flow array
    flow_uv = np.stack((flow_x, flow_y), axis=-1)

    # The validity mask often needs to be boolean or uint8
    validity_mask = (validity_mask == 1).astype(np.uint8)  # Convert to 0/1 byte mask

    return flow_uv, validity_mask


# Example usage
if __name__ == "__main__":
    B, H, W = 2, 10, 15  # Example batch size, height, and width
    flow = np.random.uniform(-H, H, size=(B, H, W, 2))
    flow[..., 1] = np.random.uniform(-W, W, size=(B, H, W))  # Ensure channel 1 range

    normalizer = FlowNormalizer(H, W)
    normalized_flow = normalizer.normalize(flow)
    unnormalized_flow = normalizer.unnormalize(normalized_flow)

    print("Original Flow:", flow)
    print("Normalized Flow:", normalized_flow)
    print("Unnormalized Flow:", unnormalized_flow)

    # Check if unnormalization matches the original flow
    assert np.allclose(flow, unnormalized_flow, atol=1e-4), "Unnormalized flow does not match the original!"
