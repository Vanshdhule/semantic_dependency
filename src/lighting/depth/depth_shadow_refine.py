# src/lighting/depth/depth_shadow_refine.py

import numpy as np


def refine_shadow_with_depth(
    object_mask,
    shadow_mask,
    depth_map,
    light_direction,
    max_depth_jump=0.05
):
    """
    Refine shadow mask using depth ordering along light direction
    """

    refined_shadow = np.zeros_like(shadow_mask)
    h, w = shadow_mask.shape

    # Normalize light direction
    ld = np.array(light_direction)
    ld = ld / (np.linalg.norm(ld) + 1e-6)

    # Object edge pixels
    obj_y, obj_x = np.where(object_mask > 0)

    for y, x in zip(obj_y, obj_x):
        d_obj = depth_map[y, x]

        # Trace along light direction
        for step in range(1, 100):
            nx = int(x + ld[0] * step)
            ny = int(y + ld[1] * step)

            if nx < 0 or ny < 0 or nx >= w or ny >= h:
                break

            if shadow_mask[ny, nx] == 0:
                continue

            d_shadow = depth_map[ny, nx]

            # Depth consistency check
            if d_shadow > d_obj and abs(d_shadow - d_obj) < max_depth_jump:
                refined_shadow[ny, nx] = 255

    return refined_shadow


if __name__ == "__main__":
    print("Depth-refined shadow module loaded successfully")
