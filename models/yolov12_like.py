import torch.nn as nn

from models.backbone import CustomBackbone
from models.neck import SimpleFPN
from models.head import DetectionHead
from hooks.feature_hook import hook_fn


class YOLOv12Like(nn.Module):
    """
    YOLOv12-style architecture (research reimplementation)
    """

    def __init__(self):
        super().__init__()

        self.backbone = CustomBackbone(channels=[32, 64, 128], depth=[1, 2, 2])

        # Register hooks for TA analysis
        self.backbone.stages[0].register_forward_hook(hook_fn("stage1"))
        self.backbone.stages[1].register_forward_hook(hook_fn("stage2"))
        self.backbone.stages[2].register_forward_hook(hook_fn("stage3"))

        self.neck = SimpleFPN(in_channels=[32, 64, 128], out_ch=128)

        self.head = DetectionHead(in_ch=128, num_classes=1, ripeness_classes=4)

    def forward(self, x):
        feats = self.backbone(x)
        neck_feats = self.neck(feats)

        # Use deepest feature for simplicity
        out = self.head(neck_feats[-1])
        return out
