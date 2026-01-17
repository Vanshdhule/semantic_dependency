import torch
import torchvision.models as models
import torchvision.transforms as T
import cv2
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# Load image
# -----------------------------
def load_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

# -----------------------------
# Extract CNN feature maps
# -----------------------------
def extract_features(image):
    model = models.resnet50(pretrained=True)
    model.eval()

    features = []

    def hook(_, __, output):
        features.append(output.detach())

    # Mid-level features capture object + shadow info
    model.layer3.register_forward_hook(hook)

    transform = T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    inp = transform(image).unsqueeze(0)

    with torch.no_grad():
        model(inp)

    return features[0][0]  # (C, H, W)

# -----------------------------
# Non-local feature correlation
# -----------------------------
def compute_correlation(feature_map):
    C, H, W = feature_map.shape
    f = feature_map.view(C, -1)            # (C, H*W)
    corr = torch.matmul(f.T, f)            # (H*W, H*W)
    corr = corr / corr.max()
    return corr.cpu().numpy()

# -----------------------------
# Visualization
# -----------------------------
def visualize(image, corr):
    plt.figure(figsize=(14, 5))

    plt.subplot(1, 2, 1)
    plt.title("Input Image")
    plt.imshow(image)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Non-local Feature Correlation")
    plt.imshow(corr, cmap="inferno")
    plt.colorbar(fraction=0.046)
    plt.axis("off")

    plt.tight_layout()
    plt.show()

# -----------------------------
# Run
# -----------------------------
if __name__ == "__main__":
    img_path = "data/raw/sample_pole.jpg"
    img = load_image(img_path)

    features = extract_features(img)
    corr = compute_correlation(features)

    visualize(img, corr)
