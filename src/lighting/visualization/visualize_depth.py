# src\lighting\visualization\visualize_depth.py

import cv2
import matplotlib.pyplot as plt

from src.lighting.depth.depth_estimation import load_midas, estimate_depth
from src.lighting.depth.depth_utils import normalize_depth, smooth_depth, depth_gradient


def main():
    img = cv2.imread("data/raw/sample_pole.jpg")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    model, transform = load_midas()
    depth = estimate_depth(img, model, transform)

    depth_n = normalize_depth(depth)
    depth_s = smooth_depth(depth_n)
    depth_g = depth_gradient(depth_s)

    plt.figure(figsize=(12,4))

    plt.subplot(1,3,1)
    plt.title("Normalized Depth")
    plt.imshow(depth_n, cmap="inferno")
    plt.axis("off")

    plt.subplot(1,3,2)
    plt.title("Smoothed Depth")
    plt.imshow(depth_s, cmap="inferno")
    plt.axis("off")

    plt.subplot(1,3,3)
    plt.title("Depth Gradient")
    plt.imshow(depth_g, cmap="gray")
    plt.axis("off")

    plt.show(block=True)

    cv2.imwrite("data/depth/depth_map.png", (depth * 255).astype("uint8"))

if __name__ == "__main__":
    main()
