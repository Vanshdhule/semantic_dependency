# src/segmentation/validation/dependency_metrics.py

import cv2
import torch
import timm
import numpy as np
from torchvision import transforms

# ---------------- CONFIG ----------------
IMAGE_PATH = "data/raw/sample.jpg"
OBJECT_MASK_PATH = "data/masks/object_mask.png"
SHADOW_MASK_PATH = "data/shadows/shadow_mask_refined.png"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ----------------------------------------


def load_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def load_mask(path):
    mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    return (mask > 0).astype(np.uint8)


def enable_attention_return(model):
    attn_maps = []

    for block in model.blocks:
        orig_forward = block.attn.forward

        def forward_with_attn(x, attn_mask=None, orig_forward=orig_forward, block=block):
            B, N, C = x.shape
            qkv = block.attn.qkv(x).reshape(B, N, 3, block.attn.num_heads, C // block.attn.num_heads)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)

            attn = (q @ k.transpose(-2, -1)) * block.attn.scale
            attn = attn.softmax(dim=-1)

            attn_maps.append(attn.detach())

            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
            x = block.attn.proj(x)
            return x

        block.attn.forward = forward_with_attn

    return attn_maps


if __name__ == "__main__":

    print("[R-S4] Loading data...")
    image = load_image(IMAGE_PATH)
    obj_mask = load_mask(OBJECT_MASK_PATH)
    shd_mask = load_mask(SHADOW_MASK_PATH)

    h, w = image.shape[:2]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224, 224)),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    print("[R-S4] Loading ViT...")
    model = timm.create_model("vit_base_patch16_224", pretrained=True)
    model.eval().to(DEVICE)

    print("[R-S4] Capturing attention...")
    attn_maps = enable_attention_return(model)

    with torch.no_grad():
        _ = model(img_tensor)

    attn = attn_maps[-1][0].mean(0)

    # remove CLS token
    attn = attn[1:, 1:]

    tokens = int(np.sqrt(attn.shape[0]))
    attn_map = attn.mean(0).reshape(tokens, tokens)

    attn_map = cv2.resize(attn_map.cpu().numpy(), (w, h))
    attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)

    # Metrics
    shadow_attention = attn_map[shd_mask == 1]
    object_attention = attn_map[obj_mask == 1]
    background_attention = attn_map[(obj_mask == 0) & (shd_mask == 0)]

    print("\n📊 SEMANTIC DEPENDENCY METRICS")
    print("--------------------------------")
    print(f"Avg attention on SHADOW pixels     : {shadow_attention.mean():.4f}")
    print(f"Avg attention on OBJECT pixels     : {object_attention.mean():.4f}")
    print(f"Avg attention on BACKGROUND pixels : {background_attention.mean():.4f}")

    ratio = shadow_attention.mean() / (background_attention.mean() + 1e-6)
    print(f"\nShadow vs Background attention ratio: {ratio:.2f}x")

    if ratio > 1.3:
        print("✅ Strong semantic dependency detected")
    else:
        print("⚠ Weak dependency — consider better image")
