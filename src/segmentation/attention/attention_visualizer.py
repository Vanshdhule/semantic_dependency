# src/segmentation/attention/attention_visualizer.py

import matplotlib.pyplot as plt
import numpy as np

def visualize_attention(attention, title="Attention Map"):
    """
    attention: (N, N)
    """
    plt.figure(figsize=(6,6))
    plt.imshow(attention, cmap="inferno")
    plt.colorbar()
    plt.title(title)
    plt.xlabel("Key Pixels")
    plt.ylabel("Query Pixels")
    plt.tight_layout()
    plt.show()
