import cv2
from src.inpainting.post_processing import post_process

# Load images
original = cv2.imread("data/raw/sample_pole.jpg")
generated = cv2.imread("outputs/final_images/semantic_dependency_result.png")
mask = cv2.imread("data/masks/sample_pole_mask.png", 0)

# Resize for safety
original = cv2.resize(original, (512, 512))
generated = cv2.resize(generated, (512, 512))
mask = cv2.resize(mask, (512, 512))

# Apply post-processing
final = post_process(original, generated, mask)

# Save result
cv2.imwrite(
    "outputs/final_images/post_processed_test.png",
    final
)

print("✅ Phase 7.1 post-processing test complete")
