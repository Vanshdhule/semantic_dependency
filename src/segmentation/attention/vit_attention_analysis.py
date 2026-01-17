# src/segmentation/attention/vit_attention_analysis.py

import torch
import timm
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_PATH = "data/raw/sample.jpg"


# ---------------------------------------
# Load image
# ---------------------------------------
def load_image(path, size=224):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path.resolve()}")

    img = cv2.imread(str(path))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size))
    img = img / 255.0

    img = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).float()
    return img


# ---------------------------------------
# Attention capture
# ---------------------------------------
attn_maps = []

def replace_attention_forward(attn_module):
    original_forward = attn_module.forward

    def forward_with_attn(x):
        B, N, C = x.shape
        qkv = attn_module.qkv(x)
        qkv = qkv.reshape(B, N, 3, attn_module.num_heads, C // attn_module.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * attn_module.scale
        attn = attn.softmax(dim=-1)

        attn_maps.append(attn.detach().cpu())

        out = (attn @ v).transpose(1, 2).reshape(B, N, C)
        out = attn_module.proj(out)
        out = attn_module.proj_drop(out)
        return out

    attn_module.forward = forward_with_attn


# ---------------------------------------
# Main
# ---------------------------------------
model = timm.create_model("vit_base_patch16_224", pretrained=True)
model.eval().to(DEVICE)

# Replace attention in LAST block
replace_attention_forward(model.blocks[-1].attn)

image = load_image(IMAGE_PATH).to(DEVICE)

with torch.no_grad():
    _ = model(image)

# ---------------------------------------
# Visualize attention
# ---------------------------------------
attn = attn_maps[-1][0]          # (heads, tokens, tokens)
attn = attn.mean(dim=0)          # average heads
attn = attn[1:, 1:]              # remove CLS token

plt.figure(figsize=(6, 6))
plt.imshow(attn.numpy(), cmap="inferno")
plt.colorbar()
plt.title("ViT Semantic Attention (Last Layer)")
plt.axis("off")
plt.tight_layout()
plt.show()
