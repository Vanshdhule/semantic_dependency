# File: src/lighting/visualize_intrinsic.py


import cv2
import matplotlib.pyplot as plt

from .intrinsic_decomposition import intrinsic_decompose
from .reflectance_utils import normalize_reflectance
from .shading_utils import normalize_shading



img = cv2.imread("data/raw/sample_pole.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

R, S = intrinsic_decompose(img)

R = normalize_reflectance(R)
S = normalize_shading(S)

plt.figure(figsize=(12,4))
plt.subplot(1,3,1); plt.title("Input"); plt.imshow(img); plt.axis("off")
plt.subplot(1,3,2); plt.title("Reflectance"); plt.imshow(R); plt.axis("off")
plt.subplot(1,3,3); plt.title("Shading"); plt.imshow(S.squeeze(), cmap="gray"); plt.axis("off")
plt.show()
