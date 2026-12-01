import torch
from torch import nn
from torch.nn import functional as F

from birdclef.models.adapter import Adapter

class ProtoHeads(nn.Module):
    """Local (prototype) and global heads on a frozen feature map. Output column self.n_birds = "no bird"."""

    def __init__(self, D, init_protos, *, n_birds, n_background, prototypes_per_class):
        super().__init__()
        self.n_birds = n_birds
        self.n_background, self.J = n_background, prototypes_per_class
        self.protos = nn.Parameter(init_protos.clone())                      # [self.n_birds*self.J + self.n_background, D]
        self.w = nn.Parameter(torch.ones(self.n_birds, self.J))                             # [APN] weights start at 1
        self.b = nn.Parameter(torch.full((self.n_birds,), -2.0))                       # [APN] bias starts at -2
        self.w_bg = nn.Parameter(torch.ones(self.n_background))
        self.b_bg = nn.Parameter(torch.tensor(-2.0))
        self.glob = nn.Linear(D, self.n_birds + 1)                                     # [ours] global head

    def forward(self, feat):
        B, D = feat.shape[:2]
        f = F.normalize(feat.float().flatten(2), dim=1)                      # [B, D, HW]
        p = F.normalize(self.protos, dim=1)                                  # [P, D]
        sim = torch.einsum("pd,bdn->bpn", p, f)                              # cosine similarity [B, P, HW]
        smax, arg = sim.max(-1)                                              # best match per prototype [B, P]
        s_cls = smax[:, : self.n_birds * self.J].view(B, self.n_birds, self.J)
        local = (s_cls * F.relu(self.w)).sum(-1) + self.b                   # non-negative class weights [APN]
        local_bg = (smax[:, self.n_birds * self.J:] * F.relu(self.w_bg)).sum(-1) + self.b_bg
        glob = self.glob(feat.float().mean((2, 3)))
        return {"local": torch.cat([local, local_bg[:, None]], 1), "global": glob,
                "s_cls": s_cls, "smax": smax, "arg": arg, "f": f}
