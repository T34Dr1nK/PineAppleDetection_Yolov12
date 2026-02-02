import torch.nn as nn


class DetectionHead(nn.Module):
    """
    Detection + Ripeness Head (decoupled)
    """

    def __init__(self, in_ch, num_classes=1, ripeness_classes=4):
        super().__init__()
        self.bbox = nn.Conv2d(in_ch, 4, 1)
        self.cls = nn.Conv2d(in_ch, num_classes, 1)
        self.ripen = nn.Conv2d(in_ch, ripeness_classes, 1)

    def forward(self, x):
        return {"bbox": self.bbox(x), "class": self.cls(x), "ripeness": self.ripen(x)}
