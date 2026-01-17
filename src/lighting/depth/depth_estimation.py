# src/lighting/depth/depth_estimation.py

import torch
import numpy as np


def load_midas(model_type="MiDaS_small"):
    print("[INFO] Loading MiDaS model...")

    model = torch.hub.load(
        "intel-isl/MiDaS",
        model_type,
        trust_repo=True
    )
    model.eval()

    transforms = torch.hub.load(
        "intel-isl/MiDaS",
        "transforms",
        trust_repo=True
    )

    if model_type in ["DPT_Large", "DPT_Hybrid"]:
        transform = transforms.dpt_transform
    else:
        transform = transforms.small_transform

    return model, transform


def estimate_depth(image, model, transform):
    input_batch = transform(image)


    with torch.no_grad():
        prediction = model(input_batch)

        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=image.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    return prediction.cpu().numpy()


def normalize_depth(depth):
    d_min = depth.min()
    d_max = depth.max()
    return (depth - d_min) / (d_max - d_min + 1e-6)


if __name__ == "__main__":
    print("Depth estimation module loaded successfully")
