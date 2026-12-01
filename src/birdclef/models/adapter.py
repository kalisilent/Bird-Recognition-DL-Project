import torch
from torch import nn
from torch.nn import functional as F

class Adapter(nn.Module):
    """[ADP] residual bottleneck on the feature map; starts as the identity."""

    def __init__(self, D, r):
        super().__init__()
        self.down, self.up = nn.Conv2d(D, r, 1), nn.Conv2d(r, D, 1)
        nn.init.zeros_(self.up.weight); nn.init.zeros_(self.up.bias)

    def forward(self, f):
        return f + self.up(F.gelu(self.down(f)))
