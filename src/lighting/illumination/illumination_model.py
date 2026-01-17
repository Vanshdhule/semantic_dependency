# File: src/lighting/illumination/illumination_model.py

import numpy as np

def compute_confidence(shadow_mask, penumbra_mask, light_dir):
    """
    Compute confidence score for illumination estimation.
    """

    if light_dir is None:
        return 0.0

    shadow_strength = shadow_mask.sum() / shadow_mask.size
    penumbra_strength = penumbra_mask.sum() / penumbra_mask.size

    confidence = (
        0.5 * 1.0 +
        0.3 * shadow_strength +
        0.2 * penumbra_strength
    )

    return float(min(confidence, 1.0))


def build_illumination_model(light_dir, elevation, shadow_mask, penumbra_mask):
    """
    Build unified illumination representation.
    """

    confidence = compute_confidence(
        shadow_mask,
        penumbra_mask,
        light_dir
    )

    illumination = {
        "direction": tuple(light_dir.tolist()),
        "elevation": elevation,
        "confidence": round(confidence, 3)
    }

    return illumination
