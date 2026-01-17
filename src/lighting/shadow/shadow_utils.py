# src/lighting/shadow/shadow_utils.py

import numpy as np
import matplotlib.pyplot as plt

def refine_shadow_with_reflectance(shadow_mask, reflectance, tolerance=0.1):
    """
    Remove false shadow detections using reflectance similarity
    """
    gray = reflectance.mean(axis=2)

    shadow_pixels = gray[shadow_mask > 0]

    if len(shadow_pixels) == 0:
        return shadow_mask

    mean_ref = shadow_pixels.mean()
    diff = np.abs(gray - mean_ref)

    refined = (shadow_mask > 0) & (diff < tolerance)
    return refined.astype(np.uint8) * 255


def plot_shading_histogram(shading):
    """
    Plot histogram of shading intensities
    """
    s = shading.squeeze().flatten()
    plt.hist(s, bins=100)
    plt.title("Shading Intensity Histogram")
    plt.xlabel("Intensity")
    plt.ylabel("Frequency")
    plt.show()
