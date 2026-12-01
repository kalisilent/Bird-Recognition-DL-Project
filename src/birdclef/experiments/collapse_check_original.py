# ── Background-prototype collapse check (runs on the saved v2 outputs; no training) ──
import glob, os, numpy as np, torch, torch.nn.functional as F, pandas as pd

# 1) find the v2 output folder (attach the v2 notebook's output as an input first)
cands = sorted(glob.glob("/kaggle/input/**/protoself_v2", recursive=True)) + \
        sorted(glob.glob("/kaggle/working/protoself_v2")) + [os.environ.get("V2_DIR", "")]
V2 = next(c for c in cands if c and os.path.isdir(os.path.join(c, "models")))
print("v2 outputs:", V2)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# 2) cached feature maps: soundscape windows (792) and focal replay windows (4000)
def load_feat(name):
    p = os.path.join(V2, "cache", f"{name}.pt")
    return torch.load(p, weights_only=False)["feat"] if os.path.exists(p) else None
FEATS = {"soundscape windows": load_feat("lss_files"), "focal windows": load_feat("focal_replay")}
FEATS = {k: v for k, v in FEATS.items() if v is not None}
print({k: tuple(v.shape) for k, v in FEATS.items()})


def offdiag_cos(p):
    p = F.normalize(p.float(), dim=1)
    s = p @ p.T
    n = len(p)
    return s[~torch.eye(n, dtype=torch.bool, device=s.device)].view(n, n - 1) if n > 1 else s[:0]


def adapter_fn(sd):
    if "adapter.down.weight" not in sd:
        return lambda f: f
    dw, db = sd["adapter.down.weight"].to(dev), sd["adapter.down.bias"].to(dev)
    uw, ub = sd["adapter.up.weight"].to(dev), sd["adapter.up.bias"].to(dev)
    return lambda f: f + F.conv2d(F.gelu(F.conv2d(f, dw, db)), uw, ub)


@torch.no_grad()
def usage(sd, n_bg, feat, bs=64):
    """Per patch: which background prototype matches best, and does background beat every bird prototype?"""
    P = F.normalize(sd["protos"].to(dev).float(), dim=1)
    bird, bg = P[:-n_bg], P[-n_bg:]
    ad = adapter_fn(sd)
    counts = torch.zeros(n_bg, device=dev)
    bg_wins, total = 0, 0
    for i in range(0, len(feat), bs):
        f = ad(feat[i:i + bs].to(dev).float())
        f = F.normalize(f.flatten(2), dim=1)                      # [B, D, HW]
        s_bg = torch.einsum("pd,bdn->bpn", bg, f)                # [B, n_bg, HW]
        s_bird = torch.einsum("pd,bdn->bpn", bird, f).amax(1)    # best bird match per patch [B, HW]
        best_bg, arg = s_bg.max(1)
        counts += torch.bincount(arg.flatten(), minlength=n_bg).float()
        bg_wins += int((best_bg > s_bird).sum()); total += best_bg.numel()
    share = (counts / counts.sum()).cpu().numpy()
    ent = float(-(share[share > 0] * np.log(share[share > 0])).sum() / np.log(n_bg)) if n_bg > 1 else 1.0
    return share, ent, bg_wins / max(total, 1)


rows, usage_tabs = [], {}
for path in sorted(glob.glob(os.path.join(V2, "models", "base_V*.pt"))):
    v = os.path.basename(path)[5:-3]
    sd = torch.load(path, map_location="cpu", weights_only=True)
    n_bg = int(sd["w_bg"].numel())
    NB, J = sd["w"].shape
    P = sd["protos"].float()
    bg, bird = P[-n_bg:], P[: NB * J]
    c_bg = offdiag_cos(bg)
    # bird prototypes: similarity between the J prototypes of the same species (orthogonality loss keeps it low)
    pb = F.normalize(bird, dim=1).view(NB, J, -1)
    within = (pb @ pb.transpose(1, 2))[:, ~torch.eye(J, dtype=torch.bool)].mean().item() if J > 1 else float("nan")
    sv = torch.linalg.svdvals(F.normalize(bg, dim=1))
    eff_rank = float(torch.exp(-(sv ** 2 / (sv ** 2).sum() * torch.log(sv ** 2 / (sv ** 2).sum() + 1e-12)).sum()))
    w_bg = torch.relu(sd["w_bg"]).numpy()
    row = {"variant": v, "background prototypes": n_bg,
           "bg mean cosine (0=different, 1=identical)": round(c_bg.mean().item(), 3),
           "bg max cosine": round(c_bg.max().item(), 3),
           "bg effective rank (max = n_bg)": round(eff_rank, 2),
           "bg weights > 0.01": f"{int((w_bg > 0.01).sum())}/{n_bg}",
           "bird: same-species mean cosine": round(within, 3)}
    for name, feat in FEATS.items():
        share, ent, win = usage(sd, n_bg, feat)
        row[f"bg usage evenness, {name} (1=even)"] = round(ent, 2)
        row[f"patches where bg beats all birds, {name}"] = f"{win:.0%}"
        usage_tabs[(v, name)] = share
    rows.append(row)

RES = pd.DataFrame(rows).set_index("variant")
# reference: how similar are two RANDOM patches anyway? (features can be similar in general)
g = torch.Generator().manual_seed(0)
for name, feat in FEATS.items():
    f = feat.float().flatten(2)                                   # [N, D, HW]
    i = torch.randint(0, f.shape[0], (2000,), generator=g); j = torch.randint(0, f.shape[2], (2000,), generator=g)
    sample = f[i, :, j]
    print(f"reference: mean cosine between 2 random patches ({name}) = {offdiag_cos(sample).mean().item():.3f}")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(RES.T.to_string())
print("\nShare of patches each background prototype wins (soundscape windows):")
for (v, name), share in usage_tabs.items():
    if name == "soundscape windows":
        print(f"  {v}: " + " ".join(f"{x:.0%}" for x in share))
print("""
How to read:
- bg mean cosine near 1 (and well above the random-patch reference), effective rank near 1, or one prototype winning almost all patches = COLLAPSED
  (the background prototypes became the same pattern).
- bg weights > 0.01: how many background prototypes still count at all.
- 'patches where bg beats all birds': how often a background prototype matches a patch better than any bird
  prototype. In v1/v2 this has NO effect on bird scores (background does not compete); it shows how much it
  COULD matter if it did.
- bird same-species cosine: sanity check that a bird's 5 prototypes stayed different (orthogonality loss).""")
