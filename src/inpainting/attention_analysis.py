import torch
import timm
import cv2
import matplotlib.pyplot as plt

# ---------------------------
# Image loader
# ---------------------------
def load_image(path, size=224):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size))
    img = img / 255.0
    img = torch.tensor(img).permute(2, 0, 1).unsqueeze(0).float()
    return img

# ---------------------------
# Global storage
# ---------------------------
attn_maps = []
attn_block = None  # will be set after model creation

# ---------------------------
# Correct forward hook
# ---------------------------
def qkv_hook(module, input, output):
    # module = qkv Linear layer
    # output = (B, N, 3*C)
    B, N, C3 = output.shape
    C = C3 // 3

    qkv = output.reshape(
        B, N, 3, attn_block.num_heads, C // attn_block.num_heads
    ).permute(2, 0, 3, 1, 4)

    q, k, v = qkv[0], qkv[1], qkv[2]

    attn = (q @ k.transpose(-2, -1)) * attn_block.scale
    attn = attn.softmax(dim=-1)

    attn_maps.append(attn)

# ---------------------------
# Load model
# ---------------------------
model = timm.create_model("vit_base_patch16_224", pretrained=True)
model.eval()

attn_block = model.blocks[0].attn
attn_block.qkv.register_forward_hook(qkv_hook)

# ---------------------------
# Forward pass
# ---------------------------
img = load_image("data/raw/sample_car.jpg")
with torch.no_grad():
    _ = model(img)

# ---------------------------
# Visualize attention
# ---------------------------
attn = attn_maps[0]        # (B, heads, tokens, tokens)
attn = attn.mean(dim=1)[0]
attn = attn[1:, 1:]        # remove CLS token

plt.figure(figsize=(6, 6))
plt.imshow(attn.cpu(), cmap="inferno")
plt.title("ViT Attention — Explicit Semantic Dependency")
plt.colorbar()
plt.show()
