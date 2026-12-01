import torch
from torch import nn
from torch.nn import functional as F

class SEGate(nn.Module):
    """[SE] squeeze-and-excitation: learns how much each of the 1,024 channels should count; starts near 'keep all'."""

    def __init__(self, D, r):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(D, D // r), nn.Linear(D // r, D)
        nn.init.zeros_(self.fc2.weight); nn.init.constant_(self.fc2.bias, 3.0)    # sigmoid(3) = 0.95

    def forward(self, f):
        g = torch.sigmoid(self.fc2(F.relu(self.fc1(f.mean((2, 3))))))
        return f * g[:, :, None, None]
