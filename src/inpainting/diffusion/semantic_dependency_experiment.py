# src\inpainting\diffusion\semantic_dependency_engine.py

import torch
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline
from .semantic_conditioning import combine_object_shadow_masks
from .attention_interceptor import AttentionInterceptor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

pipe = StableDiffusionInpaintPipeline.from_pretrained(
    "runwayml/stable-diffusion-inpainting",
    torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32
).to(DEVICE)

pipe.enable_attention_slicing()

attn = AttentionInterceptor()
attn.register(pipe)

image = Image.open("data/raw/sample.jpg").resize((512, 512))
mask = combine_object_shadow_masks(
    "data/masks/sample_pole_mask.png",
    "data/shadows/sample_pole_shadow.png"
).resize((512, 512))

result = pipe(
    prompt="empty realistic scene, consistent lighting, no shadows",
    negative_prompt="ghost shadows, artifacts",
    image=image,
    mask_image=mask,
    num_inference_steps=50,
    guidance_scale=8.0
).images[0]

result.save("outputs/diffusion/final_semantic_dependency.png")
print("🔥 Semantic Dependency Engine complete")
