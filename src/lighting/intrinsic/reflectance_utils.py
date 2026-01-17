# src/lighting/intrinsic/reflectance_utils.py
"""
Utilities for reflectance component processing and analysis.
"""

import numpy as np

def normalize_reflectance(reflectance):
    """
    Normalize reflectance to [0,1]
    """
    reflectance = reflectance / (reflectance.max() + 1e-6)
    reflectance = np.clip(reflectance, 0, 1)
    return reflectance
