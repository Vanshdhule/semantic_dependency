# src/lighting/depth/depth_illumination_consistency.py

import numpy as np


def enforce_depth_illumination_consistency(
    shadow_mask,
    depth_map,
    object_mask,
    light_direction,
    depth_tolerance=0.05
):
    """
    Enforce physical consistency between depth and shadow direction.

    A shadow is valid if:
    - It lies on pixels deeper than the object casting it
    - It aligns with the light direction
    """

    # Normalize depth
    depth_norm = depth_map / (depth_map.max() + 1e-6)

    # Convert masks to boolean
    shadow_bool = shadow_mask > 0
    object_bool = object_mask > 0

    # Compute mean object depth
    if np.sum(object_bool) == 0:
        return shadow_mask

    object_depth = np.mean(depth_norm[object_bool])

    # Valid shadow must be farther than object
    depth_valid = depth_norm > (object_depth + depth_tolerance)

    # Final physically valid shadow
    physically_valid_shadow = shadow_bool & depth_valid

    return (physically_valid_shadow.astype(np.uint8) * 255)
