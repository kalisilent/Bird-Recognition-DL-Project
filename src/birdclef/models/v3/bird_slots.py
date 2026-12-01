import torch
from torch import nn
from torch.nn import functional as F

from birdclef.models.adapter import Adapter
from .se import SEGate
from .slot_attention import SlotAttention
from birdclef.models.losses import ortho

class SlotClassifier(nn.Module):
    """[SA] + matching loss (DETR-style [DETR]). Slot attention splits each clip into K slots without labels; each
    slot is compared (cosine) with one learned prototype per class plus a 'nothing / background' prototype.
    Training: the slot that best fits the clip's species is matched to it, every other slot to 'nothing' (with one
    species per focal clip, Hungarian matching reduces to picking that best slot); plus an unsupervised loss: the
    slots must be able to rebuild the patch features. Clip score for a class = its best slot."""

    def __init__(self, D, *, cfg, n_classes):
        super().__init__()
        self.cfg, self.n_classes = cfg, n_classes
        Ds = self.cfg.slot_dim
        self.slots = SlotAttention(D, self.cfg.n_slots_cls, Ds, self.cfg.slot_iters)
        self.cls = nn.Parameter(torch.randn(self.n_classes + 1, Ds) * Ds ** -0.5)          # class prototypes in slot space
        self.scale = nn.Parameter(torch.tensor(10.0))
        self.bias = nn.Parameter(torch.full((self.n_classes + 1,), -2.0))
        self.dec = nn.Linear(Ds, D)
        self.norm = nn.LayerNorm(D, elementwise_affine=False)

    def slot_logits(self, feat):
        x = feat.float().flatten(2).transpose(1, 2)                            # [B, N, D]
        slots, attn = self.slots(x)
        logits = self.scale * torch.einsum("bkd,cd->bkc", F.normalize(slots, dim=2), F.normalize(self.cls, dim=1))
        return logits + self.bias, slots, attn, x

    def forward(self, feat):
        return self.slot_logits(feat)[0][..., :self.n_classes].amax(1)

    def train_loss(self, feat, y, m):
        logits, slots, attn, x = self.slot_logits(feat)
        B, K, _ = logits.shape
        prim = y.argmax(1)                                                     # one primary species per focal clip
        fit = logits[torch.arange(B), :, prim] - logits[:, :, self.n_classes]               # how well each slot fits it
        best = fit.argmax(1)                                                   # matching
        tgt = torch.zeros_like(logits)
        tgt[:, :, self.n_classes] = 1                                                       # unmatched slots -> nothing
        tgt[torch.arange(B), best, self.n_classes] = 0
        tgt[torch.arange(B), best, prim] = 1
        mask = torch.ones_like(logits)
        mask[:, :, :self.n_classes] = m[:, None, :]                                         # secondary species: unknown
        match = (F.binary_cross_entropy_with_logits(logits, tgt, reduction="none") * mask).sum(-1).mean()
        rec = F.mse_loss(torch.einsum("bnk,bkd->bnd", attn, self.dec(slots)), self.norm(x))
        return match + self.cfg.rec_lambda * rec
