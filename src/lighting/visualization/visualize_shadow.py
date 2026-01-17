# src\lighting\visualization\visualize_shadow.py
import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.lighting.intrinsic_decomposition import intrinsic_decompose
from src.lighting.reflectance_utils import normalize_reflectance
from src.lighting.shading_utils import normalize_shading
from src.lighting.shadow_detection.classical_shadow import detect_shadow
from src.lighting.shadow_detection.shadow_utils import refine_shadow_with_reflectance, plot_shading_histogram
from src.lighting.shadow_detection.shadow_edges import detect_shadow_edges
from src.lighting.shadow_detection.penumbra_umbra import split_umbra_penumbra
from src.lighting.shadow_detection.shadow_ownership import shadow_belongs_to_object

img = cv2.imread("data/raw/sample_pole.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

R, S = intrinsic_decompose(img)
R = normalize_reflectance(R)
S = normalize_shading(S)

shadow = detect_shadow(S, R, thresh=None)
shadow = refine_shadow_with_reflectance(shadow, R)
print("Shadow mask non-zero pixels:", shadow.sum())



edges = detect_shadow_edges(S)
umbra, penumbra = split_umbra_penumbra(shadow, edges)

# TEMPORARY object mask for testing only
from src.lighting.shadow_detection.shadow_ownership import shadow_belongs_to_object

# TEMPORARY object mask (for testing only)
object_mask = (S.squeeze() < 0.9).astype(np.uint8) * 255

belongs, owned_shadow = shadow_belongs_to_object(
    object_mask,
    shadow,
    penumbra
)

print("Shadow belongs to object:", belongs)

plt.figure(figsize=(4,4))
plt.title("Owned Shadow")
plt.imshow(owned_shadow, cmap="gray")
plt.axis("off")
plt.show(block=True)


plt.figure(figsize=(18,4))

plt.subplot(1,4,1)
plt.title("Input")
plt.imshow(img)
plt.axis("off")

plt.subplot(1,4,2)
plt.title("Shadow Mask")
plt.imshow(shadow, cmap="gray")
plt.axis("off")

plt.subplot(1,4,3)
plt.title("Shading")
plt.imshow(S.squeeze(), cmap="gray", interpolation="nearest")
plt.axis("off")

plt.subplot(1,4,4)
plt.title("Penumbra")
plt.imshow(penumbra, cmap="gray")
plt.axis("off")

plt.tight_layout()
plt.show(block=True)


