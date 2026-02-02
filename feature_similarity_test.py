import torch
import cv2

from models.yolov12_like import YOLOv12Like
from hooks.feature_hook import FEATURES, clear_features
from utils.augment import low_light
from utils.metrics import layerwise_similarity


def load_image(path, size=320):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size, size))
    img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    return img.unsqueeze(0)


model = YOLOv12Like()
model.eval()

# Load image
img = load_image("data/sample/pineapple.jpg")

# ---- Normal light ----
clear_features()
with torch.no_grad():
    _ = model(img)
features_normal = FEATURES.copy()

# ---- Low light ----
img_low = (
    torch.from_numpy(low_light((img[0].permute(1, 2, 0).numpy() * 255).astype("uint8")))
    .permute(2, 0, 1)
    .float()
    .unsqueeze(0)
    / 255.0
)

clear_features()
with torch.no_grad():
    _ = model(img_low)
features_low = FEATURES.copy()

# ---- Similarity ----
similarity = layerwise_similarity(features_normal, features_low)

print("Cosine Similarity (Normal vs Low Light)")
for k, v in similarity.items():
    print(f"{k}: {v:.4f}")
