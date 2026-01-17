# src/segmentation/fusion/fuse_masks.py

import cv2
import numpy as np
from pathlib import Path

# ---------------- CONFIG ----------------
OBJECT_MASK_PATH = "data/masks/object_mask.png"
SHADOW_MASK_PATH = "data/shadows/shadow_mask_refined.png"
OUTPUT_PATH = "data/masks/final_removal_mask.png"
# ----------------------------------------


def load_mask(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Mask not found: {path.resolve()}")

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (mask > 0).astype(np.uint8)


def fuse_masks(object_mask, shadow_mask):
    fused = object_mask | shadow_mask

    # Close gaps between object and shadow
    kernel = np.ones((15, 15), np.uint8)
    fused = cv2.morphologyEx(fused, cv2.MORPH_CLOSE, kernel)

    # Remove tiny isolated regions
    kernel2 = np.ones((5, 5), np.uint8)
    fused = cv2.morphologyEx(fused, cv2.MORPH_OPEN, kernel2)

    return fused


def save_mask(mask, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mask * 255)


# ---------------- MAIN ----------------

if __name__ == "__main__":
    print("[R-S3] Loading masks...")
    obj_mask = load_mask(OBJECT_MASK_PATH)
    shadow_mask = load_mask(SHADOW_MASK_PATH)

    print("[R-S3] Fusing object and shadow masks...")
    final_mask = fuse_masks(obj_mask, shadow_mask)

    print("[R-S3] Saving final removal mask...")
    save_mask(final_mask, OUTPUT_PATH)

    print("✅ Final removal mask saved at:", OUTPUT_PATH)
