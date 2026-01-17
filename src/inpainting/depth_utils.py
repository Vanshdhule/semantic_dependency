import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


# -------------------------------------------------
# Load depth map from disk
# -------------------------------------------------
def load_depth(path: str, normalize: bool = True) -> np.ndarray:
    """
    Loads a depth map saved as uint8 or float image.

    Args:
        path (str): Path to depth image
        normalize (bool): Whether to normalize to [0,1]

    Returns:
        depth (np.ndarray): Depth map (H, W), float32
    """
    if not Path(path).exists():
        raise FileNotFoundError(f"Depth file not found: {path}")

    depth = cv2.imread(path, cv2.IMREAD_UNCHANGED)

    if depth is None:
        raise ValueError(f"Failed to load depth from {path}")

    depth = depth.astype(np.float32)

    # If saved as uint8, convert to [0,1]
    if depth.max() > 1.0:
        depth = depth / 255.0

    if normalize:
        depth = normalize_depth(depth)

    return depth


# -------------------------------------------------
# Normalize depth to [0,1]
# -------------------------------------------------
def normalize_depth(depth: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """
    Normalizes depth map to [0,1] range.

    Args:
        depth (np.ndarray): Raw depth
        eps (float): Small epsilon to avoid division by zero

    Returns:
        depth_norm (np.ndarray)
    """
    d_min = depth.min()
    d_max = depth.max()

    if (d_max - d_min) < eps:
        return np.zeros_like(depth)

    depth_norm = (depth - d_min) / (d_max - d_min + eps)
    return depth_norm


# -------------------------------------------------
# Resize depth map (spatial alignment)
# -------------------------------------------------
def resize_depth(
    depth: np.ndarray,
    target_shape: tuple,
    interpolation=cv2.INTER_CUBIC,
) -> np.ndarray:
    """
    Resizes depth map to match target (H, W).

    Args:
        depth (np.ndarray): Depth map
        target_shape (tuple): (H, W)
        interpolation: OpenCV interpolation method

    Returns:
        depth_resized (np.ndarray)
    """
    h, w = target_shape
    depth_resized = cv2.resize(depth, (w, h), interpolation=interpolation)
    return depth_resized


# -------------------------------------------------
# Depth gradient (important for occlusion)
# -------------------------------------------------
def depth_gradient(depth: np.ndarray):
    """
    Computes depth gradients for occlusion reasoning.

    Returns:
        grad_x, grad_y, grad_mag
    """
    grad_x = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    grad_mag = normalize_depth(grad_mag)
    return grad_x, grad_y, grad_mag


# -------------------------------------------------
# Visualization (debug only)
# -------------------------------------------------
def visualize_depth(
    depth: np.ndarray,
    title: str = "Depth Map",
    cmap: str = "inferno",
):
    """
    Displays depth map for debugging.
    """
    plt.figure(figsize=(6, 6))
    plt.imshow(depth, cmap=cmap)
    plt.colorbar(label="Relative Depth")
    plt.title(title)
    plt.axis("off")
    plt.tight_layout()
    plt.show()
