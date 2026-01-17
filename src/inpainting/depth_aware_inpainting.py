import cv2
import numpy as np
from pathlib import Path

from .depth_utils import load_depth, resize_depth, depth_gradient
from .depth_guided_mask import expand_mask_with_depth


# -------------------------------------------------
# Core depth-aware inpainting
# -------------------------------------------------
def depth_aware_inpaint(
    image: np.ndarray,
    object_mask: np.ndarray,
    depth: np.ndarray,
    expansion_radius: int = 15,
) -> np.ndarray:
    """
    Performs depth-aware inpainting using occlusion-aware mask expansion.

    Args:
        image (np.ndarray): RGB image (H, W, 3)
        object_mask (np.ndarray): Binary mask (H, W), 0/255
        depth (np.ndarray): Normalized depth map (H, W)
        expansion_radius (int): Expansion radius for occlusion

    Returns:
        inpainted (np.ndarray): Inpainted RGB image
    """

    H, W, _ = image.shape

    # Ensure alignment
    depth = resize_depth(depth, (H, W))
    object_mask = cv2.resize(object_mask, (W, H), interpolation=cv2.INTER_NEAREST)

    # Expand mask using depth
    expanded_mask = expand_mask_with_depth(
        object_mask,
        depth,
        expansion_radius=expansion_radius,
    )

    # Compute depth gradients (protect strong edges)
    _, _, grad_mag = depth_gradient(depth)

    # Edge protection mask
    edge_mask = (grad_mag > 0.2).astype(np.uint8) * 255

    # Remove strong edges from inpainting region
    safe_inpaint_mask = expanded_mask.copy()
    safe_inpaint_mask[edge_mask > 0] = 0

    # Convert to OpenCV format
    image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    # Inpaint (classical, but geometry-aware)
    inpainted = cv2.inpaint(
        image_bgr,
        safe_inpaint_mask,
        inpaintRadius=3,
        flags=cv2.INPAINT_TELEA,
    )

    inpainted = cv2.cvtColor(inpainted, cv2.COLOR_BGR2RGB)

    return inpainted, expanded_mask, safe_inpaint_mask


# -------------------------------------------------
# Simple runner (for Phase 4 testing)
# -------------------------------------------------
if __name__ == "__main__":
    # Paths
    IMAGE_PATH = "data/raw/sample_pole.jpg"
    MASK_PATH = "data/masks/sample_pole_mask.png"
    DEPTH_PATH = "data/depth/sample_pole_depth.png"

    OUT_DIR = Path("outputs/final_images")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load inputs
    image = cv2.imread(IMAGE_PATH)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    object_mask = cv2.imread(MASK_PATH, 0)
    depth = load_depth(DEPTH_PATH)

    # Run depth-aware inpainting
    result, expanded_mask, safe_mask = depth_aware_inpaint(
        image,
        object_mask,
        depth,
    )

    # Save outputs
    cv2.imwrite(str(OUT_DIR / "inpainted_depth_aware.png"), cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(OUT_DIR / "expanded_mask.png"), expanded_mask)
    cv2.imwrite(str(OUT_DIR / "safe_inpaint_mask.png"), safe_mask)

    print("✅ Phase 4 — Depth-aware inpainting complete")
