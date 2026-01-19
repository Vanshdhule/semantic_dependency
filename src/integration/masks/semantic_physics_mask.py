# src/integration/masks/semantic_physics_mask.py

import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


OBJECT_MASK_PATH = "data/masks/object_mask.png"
OWNED_SHADOW_PATH = "data/shadows/owned_shadow.png"
OUTPUT_MASK_PATH = "data/masks/semantic_physics_mask.png"


def load_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Mask not found: {path}")
    return (mask > 0).astype(np.uint8)


def build_semantic_physics_mask(object_mask, owned_shadow):
    """
    Final authoritative removal mask:
    object ∪ physically valid shadow
    """
    fused = object_mask | owned_shadow

    # Close gaps between object and shadow
    kernel = np.ones((15, 15), np.uint8)
    fused = cv2.morphologyEx(fused, cv2.MORPH_CLOSE, kernel)

    # Remove tiny noise
    kernel_small = np.ones((5, 5), np.uint8)
    fused = cv2.morphologyEx(fused, cv2.MORPH_OPEN, kernel_small)

    return fused.astype(np.uint8) * 255


def main():
    print("[Integration I] Loading semantic object mask...")
    object_mask = load_mask(OBJECT_MASK_PATH)

    print("[Integration I] Loading physics-owned shadow mask...")
    owned_shadow = load_mask(OWNED_SHADOW_PATH)

    print("[Integration I] Building semantic + physics mask...")
    final_mask = build_semantic_physics_mask(object_mask, owned_shadow)

    Path(OUTPUT_MASK_PATH).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(OUTPUT_MASK_PATH, final_mask)

    print("✅ Semantic-Physics mask saved at:", OUTPUT_MASK_PATH)

    # ----------------------------
    # Debug Visualization
    # ----------------------------
    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 3, 1)
    plt.title("Object Mask")
    plt.imshow(object_mask * 255, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.title("Owned Shadow")
    plt.imshow(owned_shadow * 255, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.title("Semantic + Physics Mask")
    plt.imshow(final_mask, cmap="gray")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # ----------------------------
    # Optional: Depth-Aware Thresholding
    # ----------------------------
    # Uncomment below for stricter depth-based fusion:
    # depth = cv2.imread("data/depth/depth_map.png", 0)
    # if depth is not None:
    #     depth_norm = depth / 255.0
    #     fused_depth_aware = (object_mask > 0) | ((owned_shadow > 0) & (depth_norm < 0.85))
    #     fused_depth_aware = fused_depth_aware.astype(np.uint8) * 255
    #     cv2.imwrite("data/masks/semantic_physics_mask_depth_aware.png", fused_depth_aware)
    #     print("✅ Depth-aware mask saved at: data/masks/semantic_physics_mask_depth_aware.png")


if __name__ == "__main__":
    main()
