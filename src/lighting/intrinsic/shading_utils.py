# src/lighting/intrinsic/shading_utils.py

import numpy as np

def normalize_shading(shading):
    """
    Convert shading to grayscale and normalize
    """
    shading_gray = shading.mean(axis=2, keepdims=True)
    shading_gray = shading_gray / (shading_gray.max() + 1e-6)
    shading_gray = np.clip(shading_gray, 0, 1)
    return shading_gray
