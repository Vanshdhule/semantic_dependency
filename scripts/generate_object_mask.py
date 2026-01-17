import cv2
import torch
import numpy as np
from pathlib import Path
import torchvision.transforms as T
import torchvision.models as models
from PIL import Image

# -----------------------------
# Paths
# -----------------------------
IMAGE_PATH = "data/raw/sample_pole.jpg"
MASK_OUT = "data/masks/sample_pole_mask.png"

# -----------------------------
# Load image
# -----------------------------
img_pil = Image.open(IMAGE_PATH).convert("RGB")
img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

print("🔍 Attempting automatic segmentation...")

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

img_tensor = transform(img_pil).unsqueeze(0)

# -----------------------------
# Load segmentation model
# -----------------------------
model = models.segmentation.deeplabv3_resnet50(weights="DEFAULT")
model.eval()

# -----------------------------
# Run segmentation
# -----------------------------
with torch.no_grad():
    output = model(img_tensor)["out"][0]

mask = output.argmax(0).cpu().numpy()

# -----------------------------
# Choose dominant object class
# (excluding background=0)
# -----------------------------
unique, counts = np.unique(mask, return_counts=True)
class_counts = dict(zip(unique, counts))
class_counts.pop(0, None)  # remove background

if not class_counts:
    print("⚠️  No objects detected by automatic segmentation.")
    print("📝 Creating a simple manual mask instead...")
    
    # Create a simple center-focused mask as fallback
    h, w = mask.shape
    center_y, center_x = h // 2, w // 2
    
    # Create circular mask in center
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center_x)**2 + (Y - center_y)**2)
    radius = min(h, w) // 3
    binary_mask = (dist_from_center <= radius).astype(np.uint8) * 255
    
    print(f"   Created circular mask (radius={radius}px) at center")
else:
    object_class = max(class_counts, key=class_counts.get)
    binary_mask = (mask == object_class).astype(np.uint8) * 255
    print(f"✅ Detected object class: {object_class}")

# -----------------------------
# Resize back to original size
# -----------------------------
binary_mask = cv2.resize(
    binary_mask,
    img_pil.size,
    interpolation=cv2.INTER_NEAREST
)

# -----------------------------
# Show preview
# -----------------------------
preview = img_cv.copy()
preview[binary_mask > 0] = preview[binary_mask > 0] * 0.5 + np.array([0, 255, 0]) * 0.5

cv2.imshow("Mask Preview (Green = Masked Region)", preview.astype(np.uint8))
print("\n👀 Preview shown. Press any key to save, or ESC to cancel...")
key = cv2.waitKey(0)
cv2.destroyAllWindows()

if key == 27:  # ESC
    print("❌ Cancelled. Mask not saved.")
else:
    # Save mask
    Path("data/masks").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(MASK_OUT, binary_mask)
    print(f"✅ Object mask saved at {MASK_OUT}")
