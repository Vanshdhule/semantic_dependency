import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.lighting.depth.depth_estimation import load_midas, estimate_depth
from src.lighting.depth.depth_utils import normalize_depth, smooth_depth
from src.lighting.depth.depth_shadow_refine import refine_shadow_with_depth

from src.lighting.shadow.classical_shadow import detect_shadow
from src.lighting.intrinsic.intrinsic_decomposition import intrinsic_decompose
from src.lighting.intrinsic.reflectance_utils import normalize_reflectance
from src.lighting.intrinsic.shading_utils import normalize_shading
from src.lighting.depth.depth_illumination_consistency import (
    enforce_depth_illumination_consistency
)



def main():
    # ----------------------------
    # Load image
    # ----------------------------
    img = cv2.imread("data/raw/sample_pole.jpg")
    if img is None:
        raise FileNotFoundError("Image not found: data/raw/sample_pole.jpg")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ----------------------------
    # Load object mask from segmentation
    # ----------------------------
    # Load object mask from segmentation (Rushi)
    object_mask = cv2.imread("data/masks/object_mask.png", cv2.IMREAD_GRAYSCALE)
    if object_mask is None:
        raise FileNotFoundError("data/masks/object_mask.png not found")
    
    object_mask = (object_mask > 0).astype(np.uint8) * 255

    # ----------------------------
    # Intrinsic decomposition
    # ----------------------------
    R, S = intrinsic_decompose(img)
    R = normalize_reflectance(R)
    S = normalize_shading(S)

    # ----------------------------
    # Shadow detection
    # ----------------------------
    shadow_mask = detect_shadow(S, R)

    # ----------------------------
    # Depth estimation
    # ----------------------------
    model, transform = load_midas()
    depth = estimate_depth(img, model, transform)
    depth = normalize_depth(depth)
    depth = smooth_depth(depth)

    # ----------------------------
    # Depth-aware shadow validation
    # ----------------------------
    # Temporary light direction (replace with actual computation if available)
    light_direction = (0, 1)
    
    # Refine shadow using depth
    refined_shadow = refine_shadow_with_depth(
        object_mask,
        shadow_mask,
        depth,
        light_direction
    )
    
    # Enforce physical consistency
    shadow_consistent = enforce_depth_illumination_consistency(
        refined_shadow,
        depth,
        object_mask,
        light_direction
    )

    # ----------------------------
    # Original depth-aware shadow validation
    # ----------------------------
    if object_mask.sum() == 0:
        raise RuntimeError("Object mask is empty — cannot compute depth relation")

    object_depth = depth[object_mask > 0].mean()

    valid_shadow = (shadow_mask > 0) & (depth > object_depth)
    valid_shadow = valid_shadow.astype(np.uint8) * 255

    # ----------------------------
    # Visualization
    # ----------------------------
    plt.figure(figsize=(16, 4))

    plt.subplot(1, 4, 1)
    plt.title("Input Image")
    plt.imshow(img)
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.title("Depth Map")
    plt.imshow(depth, cmap="inferno")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.title("Shadow Mask")
    plt.imshow(shadow_mask, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.title("Depth-Validated Shadow")
    plt.imshow(valid_shadow, cmap="gray")
    plt.axis("off")

    plt.tight_layout()
    plt.show(block=True)
    
    # Save the physically consistent shadow
    cv2.imwrite("data/shadows/owned_shadow.png", shadow_consistent)

if __name__ == "__main__":
    main()
