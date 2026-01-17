# File: src/lighting/illumination/light_direction.py

import numpy as np

def estimate_light_direction(shadow_dir, shadow_center, object_center):
    """
    Estimate light direction from shadow direction and object-shadow geometry.

    Args:
        shadow_dir: unit vector (dx, dy)
        shadow_center: (x, y)
        object_center: (x, y)

    Returns:
        light_dir: unit vector (dx, dy)
    """

    # Vector from object to shadow
    vec_os = shadow_center - object_center
    vec_os = vec_os / (np.linalg.norm(vec_os) + 1e-6)

    # Align shadow_dir with object -> shadow direction
    if np.dot(shadow_dir, vec_os) < 0:
        shadow_dir = -shadow_dir

    # Light direction is opposite of shadow
    light_dir = -shadow_dir
    light_dir = light_dir / (np.linalg.norm(light_dir) + 1e-6)

    return light_dir
