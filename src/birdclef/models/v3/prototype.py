import torch
from torch import nn
from torch.nn import functional as F

from birdclef.models.adapter import Adapter
from .se import SEGate
from .slot_attention import SlotAttention
from birdclef.models.losses import ortho

class ProtoHead(nn.Module):
    """Prototype head [APN]: J prototypes per class, cosine similarity, best match over patches, non-negative
    weighted sum. Options: adapter / SE on the feature map, frozen rows, and background that COMPETES with the
    class prototypes for every patch:
      bg = 'static': learned background prototypes (k-means start, diversity loss);
      bg = 'slots' : background prototypes made per clip by slot attention.
    A class match at a patch is multiplied by sigmoid((class sim - best background sim) / tau): it only counts
    where it beats the background."""

    def __init__(self, D, init, frozen=None, adapter=False, se=False, bg="none", bg_init=None, *, cfg, n_classes):
        super().__init__()
        self.cfg, self.n_classes = cfg, n_classes
        self.J = self.cfg.J
        self.protos = nn.Parameter(init.clone())                              # [self.n_classes*J, D]
        self.w = nn.Parameter(torch.ones(self.n_classes, self.J))                          # [APN] weights start at 1
        self.b = nn.Parameter(torch.full((self.n_classes,), -2.0))                         # [APN] bias starts at -2
        self.register_buffer("frozen", torch.zeros(len(init), dtype=torch.bool) if frozen is None
                             else torch.as_tensor(frozen).clone(), persistent=False)
        self.adapter = Adapter(D, self.cfg.adapter_dim) if adapter else None
        self.se = SEGate(D, self.cfg.se_reduction) if se else None
        self.bg = bg
        if bg == "static":
            self.bg_protos = nn.Parameter(bg_init.clone())
        elif bg == "slots":
            self.slots = SlotAttention(D, self.cfg.n_bg_slots, self.cfg.slot_dim, self.cfg.slot_iters)
            self.slot_out = nn.Linear(self.cfg.slot_dim, D)

    def proto_matrix(self):
        p = self.protos
        return torch.where(self.frozen[:, None], p.detach(), p) if self.frozen.any() else p

    def transform(self, feat):
        f = feat.float()
        if self.se is not None:
            f = self.se(f)
        if self.adapter is not None:
            f = self.adapter(f)
        return f

    def background(self, f, fn):
        """Best background similarity per patch [B, N] (None without background)."""
        if self.bg == "static":
            return torch.einsum("kd,bdn->bkn", F.normalize(self.bg_protos, dim=1), fn).amax(1)
        if self.bg == "slots":
            slots, _ = self.slots(f.flatten(2).transpose(1, 2))
            s = F.normalize(self.slot_out(slots), dim=2)                       # [B, K, D]
            return torch.einsum("bkd,bdn->bkn", s, fn).amax(1)
        return None

    def forward(self, feat):
        f = self.transform(feat)
        B = f.shape[0]
        fn = F.normalize(f.flatten(2), dim=1)                                  # [B, D, N]
        sim = torch.einsum("pd,bdn->bpn", F.normalize(self.proto_matrix(), dim=1), fn)   # [B, self.n_classes*J, N]
        bg = self.background(f, fn)
        if bg is not None:
            sim = sim * torch.sigmoid((sim - bg[:, None, :]) / self.cfg.gate_tau)
        smax = sim.amax(-1).view(B, self.n_classes, self.J)
        return (smax * F.relu(self.w)).sum(-1) + self.b

    def extra_loss(self):
        loss = self.cfg.ortho_lambda * ortho(self.proto_matrix(), self.n_classes, self.J)
        if self.bg == "static":
            loss = loss + self.cfg.div_lambda * ortho(self.bg_protos, 1, len(self.bg_protos))
        return loss
