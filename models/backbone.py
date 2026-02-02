import torch.nn as nn


class Conv(nn.Module):
    def __init__(self, c1, c2, k=3, s=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(c1, c2, k, s, padding=k // 2, bias=False),
            nn.BatchNorm2d(c2),
            nn.SiLU(),
        )

    def forward(self, x):
        return self.conv(x)


class CustomBackbone(nn.Module):
    """
    YOLOv12-style CNN backbone
    - Adjustable depth
    - Adjustable channels
    - Returns multi-stage features
    """

    def __init__(self, channels=[32, 64, 128], depth=[1, 2, 2]):
        super().__init__()
        assert len(channels) == len(depth)

        self.stages = nn.ModuleList()
        in_ch = 3

        for ch, d in zip(channels, depth):
            layers = [Conv(in_ch, ch, k=3, s=2)]
            for _ in range(d):
                layers.append(Conv(ch, ch))
            self.stages.append(nn.Sequential(*layers))
            in_ch = ch

    def forward(self, x):
        features = []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features
