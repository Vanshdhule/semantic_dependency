# src/lighting/shadow/penumbra_umbra.py

import numpy as np

def split_umbra_penumbra(
    shadow_mask,
    edge_map,
    umbra_thresh=0.2,
    penumbra_thresh=0.05
):
    """
    Split shadow mask into umbra (hard shadow) and penumbra (soft shadow)
    """

    shadow_bool = shadow_mask > 0

    # Umbra: strong edges inside shadow
    umbra = shadow_bool & (edge_map > umbra_thresh)

    # Penumbra: weaker edges inside shadow
    penumbra = shadow_bool & (edge_map <= umbra_thresh) & (edge_map > penumbra_thresh)

    return (
        umbra.astype(np.uint8) * 255,
        penumbra.astype(np.uint8) * 255
    )
