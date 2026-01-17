# src/segmentation/shadow/shadow_segmentation.py

import cv2
import numpy as np
from pathlib import Path

# ---------------- CONFIG ----------------
IMAGE_PATH = "data/raw/sample_pole.jpg"
OBJECT_MASK_PATH = "data/masks/object_mask.png"
OUTPUT_PATH = "data/shadows/shadow_mask_raw.png"
# ----------------------------------------


def load_image(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path.resolve()}")

    img = cv2.imread(str(path))
    return img


def load_mask(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Mask not found: {path.resolve()}")

    mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return (mask > 0).astype(np.uint8)


def detect_shadow(image_bgr, object_mask):
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    L, A, B = cv2.split(lab)

    # Normalize brightness
    L_norm = cv2.normalize(L, None, 0, 255, cv2.NORM_MINMAX)

    # Shadow = darker than local average
    blur = cv2.GaussianBlur(L_norm, (25, 25), 0)
    shadow_candidates = (blur - L_norm) > 15

    shadow_candidates = shadow_candidates.astype(np.uint8)

    # Keep only shadows near object
    kernel = np.ones((25, 25), np.uint8)
    object_dilated = cv2.dilate(object_mask, kernel)

    shadow_near_object = shadow_candidates & object_dilated

    return shadow_near_object


def save_mask(mask, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), mask * 255)


# ---------------- MAIN ----------------

if __name__ == "__main__":
    print("[R-S2] Loading image and object mask...")
    image = load_image(IMAGE_PATH)
    object_mask = load_mask(OBJECT_MASK_PATH)

    print("[R-S2] Detecting shadow regions...")
    shadow_mask = detect_shadow(image, object_mask)

    print("[R-S2] Saving shadow mask...")
    save_mask(shadow_mask, OUTPUT_PATH)

    print("✅ Raw shadow mask saved at:", OUTPUT_PATH)
