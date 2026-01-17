# src/lighting/shadow/classical_shadow.py

import cv2
import numpy as np

def compute_shadow_threshold(shading_norm):
    """
    Estimate shadow threshold using histogram valley
    """
    hist, bins = np.histogram(shading_norm.flatten(), bins=100)
    valley = np.argmin(hist)
    return bins[valley]


def detect_shadow(shading, reflectance, thresh=None):
    """
    Classical shadow detection using shading suppression
    """
    shading_gray = shading.squeeze().astype(np.float32)

    shading_norm = shading_gray / (shading_gray.max() + 1e-6)

    if thresh is None:
        thresh = compute_shadow_threshold(shading_norm)

    shadow_mask = shading_norm < thresh

    shadow_mask = shadow_mask.astype(np.uint8) * 255
    shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_OPEN, np.ones((3, 3)))
    shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, np.ones((5, 5)))

    return shadow_mask

print("detect_shadow loaded")
