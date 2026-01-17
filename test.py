import cv2
from pathlib import Path
from src.inpainting.depth_utils import load_depth
from src.inpainting.depth_guided_mask import expand_mask_with_depth

# Load inputs
image = cv2.imread("data/raw/sample_pole.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

object_mask = cv2.imread("data/masks/sample_mask.png", 0)
depth = load_depth("data/depth/sample_depth.png")

# Expand mask
expanded_mask = expand_mask_with_depth(object_mask, depth)

# Save output
Path("outputs/masks_visualizations").mkdir(parents=True, exist_ok=True)
cv2.imwrite("outputs/masks_visualizations/expanded_mask.png", expanded_mask)

# Visual debug
overlay = image.copy()
overlay[expanded_mask > 0] = [0, 255, 0]

cv2.imshow("Expanded Mask Overlay", overlay)
cv2.waitKey(0)
cv2.destroyAllWindows()
