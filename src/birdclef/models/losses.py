import torch
from torch import nn
from torch.nn import functional as F

def ortho(p, n_groups, per):
    """[APN] prototypes in the same group should be orthogonal (mean squared off-diagonal cosine)."""
    if per < 2:
        return torch.zeros((), device=p.device)
    q = F.normalize(p[: n_groups * per], dim=1).view(n_groups, per, -1)
    g = q @ q.transpose(1, 2) - torch.eye(per, device=p.device)
    return (g ** 2).sum() / (n_groups * per * (per - 1))
