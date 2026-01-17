# src/lighting/shadow/shadow_ownership.py

import cv2
import numpy as np

def compute_shadow_distance(object_mask):
    """
    Distance from each pixel to nearest object pixel
    """
    object_inv = cv2.bitwise_not(object_mask)
    dist = cv2.distanceTransform(object_inv, cv2.DIST_L2, 5)
    return dist


def shadow_belongs_to_object(
    object_mask,
    shadow_mask,
    penumbra_mask,
    max_distance=30,
    penumbra_ratio_thresh=0.2
):
    """
    Decide whether shadow belongs to object
    """

    # Distance constraint
    dist_map = compute_shadow_distance(object_mask)
    close_shadow = (shadow_mask > 0) & (dist_map < max_distance)

    if close_shadow.sum() == 0:
        return False, None

    # Penumbra continuity constraint
    penumbra_overlap = (penumbra_mask > 0) & close_shadow
    ratio = penumbra_overlap.sum() / (close_shadow.sum() + 1e-6)

    belongs = ratio > penumbra_ratio_thresh

    return belongs, close_shadow.astype(np.uint8) * 255
