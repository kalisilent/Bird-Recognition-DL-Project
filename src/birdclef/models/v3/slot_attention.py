import torch
from torch import nn
from torch.nn import functional as F

class SlotAttention(nn.Module):
    """[SA] Locatello et al. 2020. K slots compete (softmax over slots) to explain the patches; 3 refinement rounds.
    Input [B, N, D] -> slots [B, K, Ds] and attention [B, N, K] (each patch's share per slot)."""

    def __init__(self, D, K, Ds, iters):
        super().__init__()
        self.K, self.Ds, self.iters, self.scale = K, Ds, iters, Ds ** -0.5
        self.norm_in, self.norm_s, self.norm_m = nn.LayerNorm(D), nn.LayerNorm(Ds), nn.LayerNorm(Ds)
        self.k, self.v = nn.Linear(D, Ds, bias=False), nn.Linear(D, Ds, bias=False)
        self.q = nn.Linear(Ds, Ds, bias=False)
        self.gru = nn.GRUCell(Ds, Ds)
        self.mlp = nn.Sequential(nn.Linear(Ds, 2 * Ds), nn.ReLU(), nn.Linear(2 * Ds, Ds))
        self.mu = nn.Parameter(torch.randn(K, Ds) * Ds ** -0.5)        # learned starting point of each slot
        self.log_sigma = nn.Parameter(torch.full((K, Ds), -2.0))

    def forward(self, x):
        B = x.shape[0]
        x = self.norm_in(x)
        k, v = self.k(x), self.v(x)
        slots = self.mu.expand(B, -1, -1)
        if self.training:
            slots = slots + self.log_sigma.exp() * torch.randn_like(slots)
        attn = None
        for _ in range(self.iters):
            prev = slots
            q = self.q(self.norm_s(slots))
            attn = torch.einsum("bnd,bkd->bnk", k, q).mul(self.scale).softmax(-1) + 1e-8   # competition over slots
            upd = torch.einsum("bnk,bnd->bkd", attn / attn.sum(1, keepdim=True), v)
            slots = self.gru(upd.reshape(-1, self.Ds), prev.reshape(-1, self.Ds)).view(B, self.K, self.Ds)
            slots = slots + self.mlp(self.norm_m(slots))
        return slots, attn
