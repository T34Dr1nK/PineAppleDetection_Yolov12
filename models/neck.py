import torch.nn as nn


class SimpleFPN(nn.Module):
    """
    Lightweight feature aggregation (YOLO-style neck)
    """

    def __init__(self, in_channels, out_ch=128):
        super().__init__()
        self.reduce_layers = nn.ModuleList(
            [nn.Conv2d(c, out_ch, 1) for c in in_channels]
        )

    def forward(self, features):
        outputs = []
        for f, reduce in zip(features, self.reduce_layers):
            outputs.append(reduce(f))
        return outputs
