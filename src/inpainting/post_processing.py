import cv2
import numpy as np


def feather_mask(mask, radius=21):
    """
    Convert hard binary mask into a soft mask
    using Gaussian blur.
    """
    if mask.ndim == 3:
        mask = mask[:, :, 0]

    mask = mask.astype(np.float32) / 255.0
    mask = cv2.GaussianBlur(mask, (radius | 1, radius | 1), 0)
    mask = np.clip(mask, 0.0, 1.0)
    return mask


def blend_with_original(original, generated, soft_mask):
    """
    Alpha blend generated image with original
    using a soft mask.
    """
    if soft_mask.ndim == 2:
        soft_mask = soft_mask[:, :, None]

    blended = (
        generated * soft_mask +
        original * (1.0 - soft_mask)
    )

    return blended.astype(np.uint8)


def post_process(original_img, generated_img, mask):
    """
    Full post-processing pipeline.
    """
    soft_mask = feather_mask(mask)
    result = blend_with_original(
        original_img,
        generated_img,
        soft_mask
    )
    return result
