# src/lighting/shadow/shadow_edges.py

import cv2
import numpy as np

def detect_shadow_edges(shading):
    """
    Detect illumination edges (shadow boundaries) using gradients
    """
    shading_gray = shading.squeeze().astype(np.float32)

    grad_x = cv2.Sobel(shading_gray, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(shading_gray, cv2.CV_32F, 0, 1, ksize=3)

    magnitude = np.sqrt(grad_x ** 2 + grad_y ** 2)
    magnitude = magnitude / (magnitude.max() + 1e-6)

    return magnitude
