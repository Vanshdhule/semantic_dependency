# src/lighting/intrinsic/intrinsic_decomposition.py
"""
Intrinsic image decomposition into reflectance and shading components.
"""

import cv2
import numpy as np

def intrinsic_decompose(image):
    """
    Input: RGB image (0–255)
    Output: reflectance, shading
    """

    img = image.astype(np.float32) / 255.0
    img = np.clip(img, 1e-4, 1.0)

    # Log domain
    log_img = np.log(img)

    # Shading via smooth filtering
    shading = cv2.GaussianBlur(log_img, (0, 0), sigmaX=15)

    # Reflectance
    reflectance = log_img - shading

    # Back to normal domain
    shading = np.exp(shading)
    reflectance = np.exp(reflectance)

    return reflectance, shading
