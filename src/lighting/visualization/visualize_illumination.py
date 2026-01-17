# File: src/lighting/illumination/visualize_illumination.py

import cv2
import numpy as np
import matplotlib.pyplot as plt

from src.lighting.intrinsic_decomposition import intrinsic_decompose
from src.lighting.reflectance_utils import normalize_reflectance
from src.lighting.shading_utils import normalize_shading

from src.lighting.shadow_detection.classical_shadow import detect_shadow
from src.lighting.shadow_detection.shadow_edges import detect_shadow_edges
from src.lighting.shadow_detection.penumbra_umbra import split_umbra_penumbra
from src.lighting.shadow_detection.shadow_ownership import shadow_belongs_to_object

from src.lighting.illumination.shadow_direction import estimate_shadow_direction
from src.lighting.illumination.light_direction import estimate_light_direction
from src.lighting.illumination.penumbra_elevation import (
    estimate_penumbra_width,
    classify_light_elevation
)
from src.lighting.illumination.illumination_model import build_illumination_model

# Load image
img = cv2.imread("data/raw/sample_pole.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Intrinsic decomposition
R, S = intrinsic_decompose(img)
R = normalize_reflectance(R)
S = normalize_shading(S)

# Shadow detection
shadow = detect_shadow(S, R)
edges = detect_shadow_edges(S)
_, penumbra = split_umbra_penumbra(shadow, edges)

# Temporary object mask
object_mask = (S.squeeze() < 0.9).astype(np.uint8) * 255

belongs, owned_shadow = shadow_belongs_to_object(
    object_mask, shadow, penumbra
)

# Shadow direction
direction, shadow_center = estimate_shadow_direction(owned_shadow)

# Object center
ys, xs = np.where(object_mask > 0)
object_center = np.array([xs.mean(), ys.mean()])

# Light direction
light_dir = estimate_light_direction(
    direction,
    shadow_center,
    object_center
)

# Elevation
width = estimate_penumbra_width(penumbra)
elevation = classify_light_elevation(width)

# Build illumination model
illumination = build_illumination_model(
    light_dir,
    elevation,
    owned_shadow,
    penumbra
)

print("\nUnified Illumination Model")
print("==========================")
for k, v in illumination.items():
    print(f"{k}: {v}")

# Visualization
cx, cy = int(object_center[0]), int(object_center[1])

if light_dir is None:
    print("Light direction not available — skipping visualization")
    exit()

dx, dy = light_dir * 200

plt.figure(figsize=(7,7))
plt.imshow(img)
plt.scatter(cx, cy, c="yellow", s=60)
plt.arrow(
    cx, cy,
    dx, dy,
    color="lime",
    width=3,
    head_width=15,
    length_includes_head=True
)
plt.title(
    f"Light Direction | Elevation: {elevation} | Confidence: {illumination['confidence']}"
)
plt.axis("off")
plt.show(block=True)
