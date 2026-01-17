# src/segmentation/object/sam_object_segmentation.py

import cv2
import numpy as np
import torch
from pathlib import Path
from segment_anything import sam_model_registry, SamAutomaticMaskGenerator

# ---------------- CONFIG ----------------
IMAGE_PATH = "data/raw/sample.jpg"
OUTPUT_PATH = "data/masks/object_mask.png"
SAM_CHECKPOINT = "models/sam/sam_vit_h_4b8939.pth"
MODEL_TYPE = "vit_h"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------------------

def load_image(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path.resolve()}")

    img = cv2.imread(str(path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def load_sam():
    sam = sam_model_registry[MODEL_TYPE](checkpoint=SAM_CHECKPOINT)
    sam.to(DEVICE)

    generator = SamAutomaticMaskGenerator(
        sam,
        points_per_side=32,
        pred_iou_thresh=0.9,
        stability_score_thresh=0.95,
        min_mask_region_area=500,
    )
    return generator


def generate_object_mask(generator, image):
    masks = generator.generate(image)
    masks = sorted(masks, key=lambda x: x["area"], reverse=True)
    return masks[0]["segmentation"].astype(np.uint8)


def save_mask(mask, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(path, mask * 255)


if __name__ == "__main__":
    print("[R-S2] Loading image...")
    image = load_image(IMAGE_PATH)

    print("[R-S2] Loading SAM...")
    generator = load_sam()

    print("[R-S2] Generating object mask...")
    mask = generate_object_mask(generator, image)

    print("[R-S2] Saving mask...")
    save_mask(mask, OUTPUT_PATH)

    print("✅ Object mask generated:", OUTPUT_PATH)
