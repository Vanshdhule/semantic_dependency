import torch
import timm
import torchvision.transforms as T
import torchvision.models as models
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

# -----------------------------
# CONFIG
# -----------------------------
IMAGE_PATH = "data/raw/sample_pole.jpg"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMG_SIZE = 224

# -----------------------------
# LOAD IMAGE
# -----------------------------
img_pil = Image.open(IMAGE_PATH).convert("RGB")

transform = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

# -----------------------------
# LOAD ViT
# -----------------------------
model = timm.create_model(
    "vit_base_patch16_224",
    pretrained=True
).to(DEVICE)

model.eval()

# -----------------------------
# PATCH ATTENTION FOR CAPTURE
# -----------------------------
attn_maps = []

def replace_attention_forward(attn_module):
    original_forward = attn_module.forward

    def forward_with_attn(x, attn_mask=None):
        B, N, C = x.shape
        qkv = attn_module.qkv(x).reshape(
            B, N, 3, attn_module.num_heads, C // attn_module.num_heads
        ).permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * attn_module.scale
        attn = attn.softmax(dim=-1)

        attn_maps.append(attn.detach().cpu())

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = attn_module.proj(x)
        return x

    attn_module.forward = forward_with_attn

# patch ONLY last block (semantic strongest)
replace_attention_forward(model.blocks[-1].attn)

# -----------------------------
# FORWARD PASS
# -----------------------------
with torch.no_grad():
    _ = model(img_tensor)

# -----------------------------
# PROCESS ATTENTION
# -----------------------------
attn = attn_maps[0][0]        # (heads, tokens, tokens)
attn = attn.mean(dim=0)       # average heads

attn = attn[1:, 1:]           # remove CLS
num_patches = int(np.sqrt(attn.shape[0]))

attn_map = attn.mean(0).reshape(num_patches, num_patches)
attn_map = cv2.resize(attn_map.numpy(), (IMG_SIZE, IMG_SIZE))
attn_map = attn_map / attn_map.max()

# -----------------------------
# SEMANTIC SEGMENTATION
# -----------------------------
seg_model = models.segmentation.deeplabv3_resnet50(pretrained=True)
seg_model.eval().to(DEVICE)

seg_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    seg_out = seg_model(seg_tensor)["out"][0]

mask = seg_out.argmax(0).cpu().numpy()
main_class = np.bincount(mask.flatten()).argmax()
semantic_mask = (mask == main_class).astype(np.uint8)

# -----------------------------
# VISUALIZATION
# -----------------------------
img_np = np.array(img_pil.resize((IMG_SIZE, IMG_SIZE)))

heatmap = cv2.applyColorMap(
    np.uint8(255 * attn_map),
    cv2.COLORMAP_INFERNO
)

overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

semantic_overlay = overlay.copy()
semantic_overlay[semantic_mask == 0] = img_np[semantic_mask == 0]

plt.figure(figsize=(18,6))

plt.subplot(1,3,1)
plt.title("Original Image")
plt.imshow(img_np)
plt.axis("off")

plt.subplot(1,3,2)
plt.title("ViT Attention")
plt.imshow(overlay)
plt.axis("off")

plt.subplot(1,3,3)
plt.title("Semantic-Constrained Attention")
plt.imshow(semantic_overlay)
plt.axis("off")

plt.tight_layout()
plt.show()
