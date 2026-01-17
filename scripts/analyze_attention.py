import os
os.environ["XFORMERS_FORCE_DISABLE"] = "1"
os.environ["DIFFUSERS_DISABLE_XFORMERS"] = "1"
os.environ["DISABLE_IP_ADAPTER"] = "1"

import torch
from PIL import Image
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from diffusers import StableDiffusionInpaintPipeline
from src.inpainting.diffusion.attention_interceptor import AttentionInterceptor
from src.inpainting.diffusion.semantic_conditioning import combine_object_shadow_masks

# ------------------------------------
# Config
# ------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_PATH = "data/raw/sample_pole.jpg"
MASK_PATH = "data/masks/sample_pole_mask.png"

OUT_DIR = Path("outputs/attention_maps")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------
# Load image + semantic mask
# ------------------------------------
image = Image.open(IMAGE_PATH).convert("RGB").resize((512, 512))

mask = combine_object_shadow_masks(
    MASK_PATH,
    MASK_PATH
).resize((512, 512))

# ------------------------------------
# Load diffusion pipeline
# ------------------------------------
pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float32,
    safety_checker=None,
    requires_safety_checker=False,
).to(DEVICE)

pipe.enable_attention_slicing()

# ------------------------------------
# Register attention hook
# ------------------------------------
attn = AttentionInterceptor()
attn.register(pipe)

# ------------------------------------
# Run SHORT diffusion (fast)
# ------------------------------------
with torch.no_grad():
    _ = pipe(
        prompt="empty realistic scene",
        image=image,
        mask_image=mask,
        num_inference_steps=5,
        guidance_scale=7.0,
    )

# ------------------------------------
# Analyze attention maps
# ------------------------------------
print(f"Collected {len(attn.attention_maps)} attention tensors")

if len(attn.attention_maps) == 0:
    raise RuntimeError("No attention maps captured")

# Use last attention block
A = attn.attention_maps[-1]

# Handle different attention shapes safely
if A.dim() == 4:
    # (B, heads, tokens, tokens)
    A = A[0].mean(dim=0)
elif A.dim() == 3:
    # (heads, tokens, tokens)
    A = A.mean(dim=0)
elif A.dim() == 2:
    # (tokens, tokens)
    pass
elif A.dim() == 1:
    # (tokens,)
    size = int(np.sqrt(A.shape[0]))
    A = A[: size * size].reshape(size, size)
else:
    raise ValueError(f"Unexpected attention shape: {A.shape}")

A = A.detach().cpu().numpy()

# Normalize
A = (A - A.min()) / (A.max() - A.min() + 1e-6)

# ------------------------------------
# Save visualization
# ------------------------------------
plt.imshow(A, cmap="hot")
plt.axis("off")
plt.title("Cross-Attention Map")

out_path = OUT_DIR / "semantic_attention_heatmap.png"
plt.savefig(out_path, bbox_inches="tight")
plt.close()

print(f"✅ Attention map saved to {out_path}")
