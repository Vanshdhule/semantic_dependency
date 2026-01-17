# src/segmentation/shadow/shadow_refinement.py

import cv2
import numpy as np
from pathlib import Path

# ---------------- CONFIG ----------------
RAW_SHADOW_PATH = "data/shadows/shadow_mask_raw.png"
REFINED_SHADOW_PATH = "data/shadows/shadow_mask_refined.png"
# ----------------------------------------


def load_mask(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Mask not found: {path.resolve()}")

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (mask > 0).astype(np.uint8)


def refine_shadow_mask(mask):
    # Remove small noise
    kernel_small = np.ones((5, 5), np.uint8)
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_small)

    # Fill holes
    kernel_large = np.ones((15, 15), np.uint8)
    filled = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel_large)

    # Smooth boundaries
    smooth = cv2.GaussianBlur(filled.astype(np.float32), (15, 15), 0)
    smooth = (smooth > 0.3).astype(np.uint8)

    return smooth


def save_mask(mask, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mask * 255)


# ---------------- MAIN ----------------

if __name__ == "__main__":
    print("[R-S2] Loading raw shadow mask...")
    raw_mask = load_mask(RAW_SHADOW_PATH)

    print("[R-S2] Refining shadow mask...")
    refined_mask = refine_shadow_mask(raw_mask)

    print("[R-S2] Saving refined shadow mask...")
    save_mask(refined_mask, REFINED_SHADOW_PATH)

    print("✅ Refined shadow mask saved at:", REFINED_SHADOW_PATH)
