import numpy as np
import cv2
from PIL import Image


def depth_to_attention_bias(depth_path, target_size=(512, 512)):
    """
    Converts depth map into a soft attention bias.
    Near pixels = lower weight
    Far pixels = higher weight
    """
    depth = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
    if depth is None:
        raise FileNotFoundError(f"Depth not found: {depth_path}")

    depth = cv2.resize(depth, target_size)
    depth = depth.astype(np.float32)

    # Normalize depth
    depth = (depth - depth.min()) / (depth.max() - depth.min() + 1e-6)

    # Invert: near objects suppressed
    bias = 1.0 - depth

    bias = Image.fromarray((bias * 255).astype(np.uint8))
    return bias
