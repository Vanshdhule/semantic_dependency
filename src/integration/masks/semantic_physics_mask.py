# src/integration/masks/semantic_physics_mask.py

import cv2
import numpy as np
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


if __name__ == "__main__":
    main()
