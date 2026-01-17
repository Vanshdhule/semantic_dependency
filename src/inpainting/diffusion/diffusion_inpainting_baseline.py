# ----------------------------------------
# MUST be first: disable optional backends
# ----------------------------------------
import os

os.environ["XFORMERS_FORCE_DISABLE"] = "1"
os.environ["DIFFUSERS_DISABLE_XFORMERS"] = "1"
os.environ["DISABLE_IP_ADAPTER"] = "1"
os.environ["TORCH_CUDA_ARCH_LIST"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

# ----------------------------------------
# Now safe to import everything else
# ----------------------------------------
import torch
from PIL import Image
from pathlib import Path
from diffusers import StableDiffusionInpaintPipeline
from src.inpainting.diffusion.depth_conditioning import depth_to_attention_bias


# ----------------------------------------
# Config
# ----------------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

IMAGE_PATH = "data/raw/sample_pole.jpg"
MASK_PATH = "data/masks/sample_pole_mask.png"

OUT_DIR = Path("outputs/diffusion")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------
# Load image & mask
# ----------------------------------------
image = Image.open(IMAGE_PATH).convert("RGB").resize((512, 512))
mask = Image.open(MASK_PATH).convert("L").resize((512, 512))

# ----------------------------------------
# Load depth (near mask)
# ----------------------------------------
depth_bias = depth_to_attention_bias(
    "data/depth/sample_pole_depth.png"
)

# ----------------------------------------
# Load pipeline (CPU-safe)
# ----------------------------------------
pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float32,
    safety_checker=None,
    requires_safety_checker=False,
)

pipe = pipe.to(DEVICE)

pipe.enable_attention_slicing()
pipe.set_progress_bar_config(disable=False)

# ----------------------------------------
# Run inpainting
# ----------------------------------------
result = pipe(
    prompt="realistic empty background, consistent lighting",
    image=image,
    mask_image=mask,
    guidance_scale=7.5,
    num_inference_steps=40,
    control_image=depth_bias
).images[0]

# ----------------------------------------
# Save result
# ----------------------------------------
out_path = OUT_DIR / "step5_1_baseline.png"
result.save(out_path)

print(f"✅ Step 5.1 complete — saved to {out_path}")
