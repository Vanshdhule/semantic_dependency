# src/inpainting/semantic_dependency_engine.py

from PIL import Image
from pathlib import Path
import cv2
import numpy as np
import torch

from diffusers import StableDiffusionInpaintPipeline

from src.inpainting.post_processing import post_process
from src.inpainting.diffusion.semantic_conditioning import combine_object_shadow_masks
from src.inpainting.diffusion.depth_conditioning import depth_to_attention_bias


class SemanticDependencyEngine:
    """
    High-level engine for semantically consistent object removal.
    Object + shadow + depth aware.
    """

    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.pipe = StableDiffusionInpaintPipeline.from_pretrained(
            "runwayml/stable-diffusion-inpainting",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            safety_checker=None,
            requires_safety_checker=False,
        ).to(self.device)

        # CPU / low-memory safe
        self.pipe.enable_attention_slicing()

    def remove_object(
        self,
        image_path: str,
        object_mask_path: str,
        shadow_mask_path: str = None,
        depth_path: str = None,
        prompt: str = "realistic empty background, consistent lighting",
        out_path: str = "outputs/final_images/semantic_dependency_result.png",
    ):
        """
        Removes object + shadow with semantic & physical consistency.
        """

        # --- Load original image ---
        image_pil = Image.open(image_path).convert("RGB").resize((512, 512))
        original_cv = cv2.imread(image_path)
        original_cv = cv2.resize(original_cv, (512, 512))

        # --- Load final semantic-physics mask ---
        # Phase IV consumes a final pre-combined mask
        mask_pil = Image.open("data/masks/semantic_physics_mask.png").convert("L").resize((512, 512))

        # --- Optional depth conditioning ---
        extra_kwargs = {}
        if depth_path:
            depth_bias = depth_to_attention_bias(depth_path)
            extra_kwargs["control_image"] = depth_bias

        # --- Diffusion inpainting ---
        result_pil = self.pipe(
            prompt=prompt,
            image=image_pil,
            mask_image=mask_pil,
            guidance_scale=7.5,
            num_inference_steps=40,
            **extra_kwargs,
        ).images[0]

        # --- Post-processing integration (PHASE 7.2) ---
        generated_np = np.array(result_pil)
        mask_np = np.array(mask_pil)

        final_np = post_process(
            original_img=original_cv,
            generated_img=generated_np,
            mask=mask_np,
        )

        # --- Save final result ---
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), final_np)

        return out_path
