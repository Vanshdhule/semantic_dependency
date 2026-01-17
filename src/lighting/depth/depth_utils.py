# src/lighting/depth/depth_utils.py

__all__ = ["normalize_depth", "smooth_depth", "depth_gradient"]


import cv2
import numpy as np


def normalize_depth(depth):
    """
    Normalize depth to [0, 1]
    """
    d_min = depth.min()
    d_max = depth.max()
    return (depth - d_min) / (d_max - d_min + 1e-6)


def smooth_depth(depth, kernel_size=7):
    """
    Smooth depth map using Gaussian blur
    """
    depth = depth.astype(np.float32)
    return cv2.GaussianBlur(
        depth,
        (kernel_size, kernel_size),
        0
    )


def depth_gradient(depth):
    """
    Compute normalized depth gradient magnitude
    """
    dx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)

    grad = np.sqrt(dx**2 + dy**2)
    grad /= grad.max() + 1e-6
    return grad


if __name__ == "__main__":
    print("Depth utilities loaded successfully")
