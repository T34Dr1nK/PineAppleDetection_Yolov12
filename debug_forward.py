import torch
from models.yolov12_like import YOLOv12Like
from hooks.feature_hook import FEATURES

model = YOLOv12Like()
model.eval()

x = torch.randn(1, 3, 320, 320)

with torch.no_grad():
    output = model(x)

print("Model Output Keys:", output.keys())

for k, v in FEATURES.items():
    print(f"{k}: {v.shape}")
