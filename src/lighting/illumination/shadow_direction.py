# File: src/lighting/illumination/shadow_direction.py

import numpy as np

def estimate_shadow_direction(shadow_mask):
    """
    Estimate dominant shadow direction using PCA.
    Returns:
        direction (dx, dy) unit vector
        center (x, y)
    """

    ys, xs = np.where(shadow_mask > 0)

    if len(xs) < 20:
        return None

    points = np.column_stack([xs, ys]).astype(np.float32)

    center = points.mean(axis=0)
    centered = points - center

    cov = np.cov(centered.T)
    eigvals, eigvecs = np.linalg.eig(cov)

    direction = eigvecs[:, np.argmax(eigvals)]
    direction = direction / (np.linalg.norm(direction) + 1e-6)

    return direction, center
