import torch
from torch import nn
from torch.nn import functional as F

from birdclef.models.adapter import Adapter

class ProtoHead(nn.Module):
    """Prototype head [APN] with J prototypes per bird and n_bg background prototypes. Output column self.n_birds = "no bird".
    frozen: bool mask over prototype rows that receive no gradient (V3)."""

    def __init__(self, D, init_protos, J, n_bg, adapter_dim=0, frozen=None, *, n_birds):
        super().__init__()
        self.n_birds = n_birds
        self.J, self.n_bg = J, n_bg
        self.protos = nn.Parameter(init_protos.clone())                       # [self.n_birds*J + n_bg, D]
        # [APN] weights start at 1 and bias at -2 for 5 prototypes; with J or n_bg != 5 the weights start at 5/J
        # (5/n_bg) so the starting logits have the same scale [ours]
        self.w = nn.Parameter(torch.full((self.n_birds, J), 5.0 / J))
        self.b = nn.Parameter(torch.full((self.n_birds,), -2.0))
        self.w_bg = nn.Parameter(torch.full((n_bg,), 5.0 / max(n_bg, 1)))
        self.b_bg = nn.Parameter(torch.tensor(-2.0))
        self.adapter = Adapter(D, adapter_dim) if adapter_dim else None
        fr = torch.zeros(len(init_protos), dtype=torch.bool) if frozen is None else torch.as_tensor(frozen)
        self.register_buffer("frozen", fr.clone(), persistent=False)

    def proto_matrix(self):
        p = self.protos
        if self.frozen.any():
            p = torch.where(self.frozen[:, None], p.detach(), p)
        return p

    def forward(self, feat):
        feat = feat.float()
        if self.adapter is not None:
            feat = self.adapter(feat)
        B, J = feat.shape[0], self.J
        f = F.normalize(feat.flatten(2), dim=1)                               # [B, D, HW]
        p = F.normalize(self.proto_matrix(), dim=1)                           # [P, D]
        smax = torch.einsum("pd,bdn->bpn", p, f).amax(-1)                     # best match per prototype [B, P]
        local = (smax[:, : self.n_birds * J].view(B, self.n_birds, J) * F.relu(self.w)).sum(-1) + self.b
        bg = (smax[:, self.n_birds * J:] * F.relu(self.w_bg)).sum(-1) + self.b_bg
        return torch.cat([local, bg[:, None]], 1)

    def ortho_loss(self):
        """[APN] prototypes of the same class should be orthogonal."""
        J = self.J
        if J < 2:
            return torch.zeros((), device=self.protos.device)
        p = F.normalize(self.proto_matrix()[: self.n_birds * J], dim=1).view(self.n_birds, J, -1)
        g = p @ p.transpose(1, 2) - torch.eye(J, device=p.device)
        return (g ** 2).sum() / (self.n_birds * J * (J - 1) / 2)
