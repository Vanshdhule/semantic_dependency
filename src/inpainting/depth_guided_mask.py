import cv2
import numpy as np
from typing import Tuple
from .depth_utils import load_depth, resize_depth, depth_gradient


# -------------------------------------------------
# Expand mask using depth gradients
# -------------------------------------------------
def expand_mask_with_depth(
    object_mask: np.ndarray,
    depth: np.ndarray,
    expansion_radius: int = 15,
    gradient_threshold: float = 0.15,
) -> np.ndarray:
    """
    Expands object mask into occluded background regions
    using depth discontinuities.

    Args:
        object_mask (np.ndarray): Binary mask (H, W), 0/255 or 0/1
        depth (np.ndarray): Normalized depth map (H, W), [0,1]
        expansion_radius (int): Max pixel expansion
        gradient_threshold (float): Sensitivity to depth edges

    Returns:
        expanded_mask (np.ndarray): Binary mask (H, W), 0/255
    """

    # Ensure mask is binary 0/1
    mask = (object_mask > 0).astype(np.uint8)

    # Compute depth gradients
    _, _, grad_mag = depth_gradient(depth)

    # Candidate occlusion regions:
    # 1. Near depth edges
    # 2. Behind the object (farther depth)
    edge_candidates = (grad_mag > gradient_threshold).astype(np.uint8)

    # Depth ordering: background is farther than object
    object_depth = np.mean(depth[mask == 1])
    background_candidates = (depth > object_depth).astype(np.uint8)

    # Combine conditions
    occlusion_candidates = edge_candidates & background_candidates

    # Expand object mask
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (expansion_radius, expansion_radius)
    )
    expanded = cv2.dilate(mask, kernel, iterations=1)

    # Keep only occlusion-consistent expansion
    expanded_mask = expanded & occlusion_candidates | mask

    return (expanded_mask * 255).astype(np.uint8)


# -------------------------------------------------
# Utility for visualization
# -------------------------------------------------
def visualize_masks(
    image: np.ndarray,
    object_mask: np.ndarray,
    expanded_mask: np.ndarray,
):
    """
    Debug visualization of mask expansion.
    """
    overlay_obj = image.copy()
    overlay_obj[object_mask > 0] = [255, 0, 0]   # red

    overlay_exp = image.copy()
    overlay_exp[expanded_mask > 0] = [0, 255, 0]  # green

    combined = cv2.addWeighted(overlay_obj, 0.5, overlay_exp, 0.5, 0)

    cv2.imshow("Object Mask (Red) vs Expanded Mask (Green)", combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
