from PIL import Image
import numpy as np

def combine_object_shadow_masks(object_mask_path, shadow_mask_path):
    obj = Image.open(object_mask_path).convert("L")
    shd = Image.open(shadow_mask_path).convert("L")

    obj = np.array(obj)
    shd = np.array(shd)

    combined = ((obj > 0) | (shd > 0)).astype("uint8") * 255
    return Image.fromarray(combined)
