import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from transformers import ZoeDepthForDepthEstimation, ZoeDepthImageProcessor

# -------------------------------
# Configuration
# -------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_PATH = "data/raw/sample_pole.jpg"
DEPTH_OUT_PATH = "data/depth/sample_depth.png"
DEPTH_VIZ_PATH = "outputs/depth_maps/sample_depth_vis.png"

# -------------------------------
# Load ZoeDepth
# -------------------------------
def load_zoedepth():
    processor = ZoeDepthImageProcessor.from_pretrained(
        "Intel/zoedepth-nyu-kitti"
    )
    model = ZoeDepthForDepthEstimation.from_pretrained(
        "Intel/zoedepth-nyu-kitti"
    ).to(DEVICE)
    model.eval()
    return processor, model

# -------------------------------
# Load image
# -------------------------------
def load_image(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

# -------------------------------
# Estimate depth
# -------------------------------
def estimate_depth(processor, model, image):
    inputs = processor(images=image, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        outputs = model(**inputs)
        depth = outputs.predicted_depth[0]

    depth = torch.nn.functional.interpolate(
        depth.unsqueeze(0).unsqueeze(0),
        size=image.shape[:2],
        mode="bicubic",
        align_corners=False,
    ).squeeze()

    depth = depth.cpu().numpy()
    return depth

# -------------------------------
# Normalize depth
# -------------------------------
def normalize_depth(depth):
    depth = depth - depth.min()
    depth = depth / (depth.max() + 1e-8)
    return depth

# -------------------------------
# Save depth
# -------------------------------
def save_depth(depth, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(path, (depth * 255).astype(np.uint8))

# -------------------------------
# Visualize depth
# -------------------------------
def visualize_depth(depth, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(6, 6))
    plt.imshow(depth, cmap="inferno")
    plt.colorbar(label="Relative Depth")
    plt.title("Monocular Depth (ZoeDepth)")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.show()

# -------------------------------
# Main
# -------------------------------
if __name__ == "__main__":
    print("[INFO] Loading ZoeDepth model...")
    processor, model = load_zoedepth()

    print("[INFO] Loading image...")
    image = load_image(IMAGE_PATH)

    print("[INFO] Estimating depth...")
    depth = estimate_depth(processor, model, image)

    print("[INFO] Normalizing depth...")
    depth_norm = normalize_depth(depth)

    print("[INFO] Saving depth...")
    save_depth(depth_norm, DEPTH_OUT_PATH)

    print("[INFO] Visualizing depth...")
    visualize_depth(depth_norm, DEPTH_VIZ_PATH)

    print("✅ Phase 4 — Step 1 (Depth Estimation) COMPLETE")
