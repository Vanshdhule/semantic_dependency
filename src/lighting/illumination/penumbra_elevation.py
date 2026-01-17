# File: src/lighting/illumination/penumbra_elevation.py

import numpy as np
import cv2

def estimate_penumbra_width(penumbra_mask):
    """
    Estimate average penumbra thickness using distance transform.
    """

    if penumbra_mask is None or penumbra_mask.sum() == 0:
        return 0.0

    penumbra_bin = (penumbra_mask > 0).astype(np.uint8)

    dist = cv2.distanceTransform(
        penumbra_bin,
        cv2.DIST_L2,
        5
    )

    values = dist[dist > 0]
    if len(values) == 0:
        return 0.0

    return float(values.mean())


def classify_light_elevation(penumbra_width):
    """
    Classify light elevation from penumbra width.
    """

    if penumbra_width < 2.0:
        return "low"
    elif penumbra_width < 6.0:
        return "medium"
    else:
        return "high"
