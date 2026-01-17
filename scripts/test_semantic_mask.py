from pathlib import Path
from src.inpainting.diffusion.semantic_conditioning import combine_object_shadow_masks

# Paths
OBJECT_MASK = "data/masks/sample_pole_mask.png"

# TEMP: reuse object mask as shadow mask if none exists
SHADOW_MASK = "data/masks/sample_pole_mask.png"

OUT_PATH = Path("outputs/diffusion/semantic_combined_mask.png")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Combine
combined = combine_object_shadow_masks(OBJECT_MASK, SHADOW_MASK)
combined.save(OUT_PATH)

print(f"✅ Semantic combined mask saved to {OUT_PATH}")
