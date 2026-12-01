"""Notebook-derived workflow. Models live in models/; stages retain original execution order.
See docs/implementation.md for provenance and runtime limitations.
"""

# ## Sources for every setting
# 
# | Tag | Source | Used for |
# |---|---|---|
# | **[APN]** | Heinrich, Sick & Scholz, *AudioProtoPNet: An interpretable deep learning model for bird sound classification*, arXiv:2404.10420, and its official code `DBD-research-group/AudioProtoPNet` | Backbone (ConvNeXt-B, frozen), log-mel input (2048 FFT, hop 256, 256 mels, mean −13.369, std 13.162), 5 prototypes per class, cosine similarity + max over positions, non-negative class weights (init 1, bias −2), asymmetric loss, orthogonality loss λ = 1.0, head learning rate 5×10⁻⁴, AdamW (weight decay 10⁻⁴), cosine schedule with 5% warm-up, batch size 64 |
# | **[ASL]** | Ridnik et al., *Asymmetric Loss for Multi-Label Classification*, ICCV 2021 (γ⁻ = 4, γ⁺ = 1, clip 0.05, as in the APN code) | Classification loss |
# | **[ADP]** | Houlsby et al., *Parameter-Efficient Transfer Learning for NLP*, ICML 2019 | Adapter: a small bottleneck with a residual connection, initialised as the identity (V4) |
# | **[P26]** | Miyaguchi, Gustineli & Cheung, *Can Tokens Compete?…*, arXiv:2607.14474 | Competition context; macro ROC-AUC per 5 s window |
# | **[Y284]** | `github.com/y284/birdclef-2026` | Session-grouped split; classes with ≤ 10 focal files are never held out |
# | **[v1]** | Our v1 run (19 Nov 2026) | Prototype learning rate 0.005 (0.05 was too high for fine-tuning) |
# 
# **Our own choices, marked [ours] in the config:**
# - the variants V1–V6;
# - the noise-augmentation recipe;
# - the soundscape fine-tuning per fold;
# - the post-processing settings: smoothing weights 0.25 / 0.5 / 0.25 and file boost 0.3. These are common BirdCLEF practice but don't come from one paper. They were fixed **before** seeing any result.
def stage_02():
    global DEVICE, DataLoader, Dataset, F, N_GPU, ON_KAGGLE, Path, TEST_MODE, ThreadPoolExecutor, asdict, ast, copy, dataclass, defaultdict, field, gc, glob, hashlib, i, json, math, nn, np, os, p, pd, random, re, replace, roc_auc_score, sf, shutil, sys, time, torch, warnings
    # ── Stage 0a · Setup ────────────────────────────────────────────────────────────
    # Only PyTorch and Hugging Face transformers are needed (both preinstalled on Kaggle).
    import os, sys, ast, gc, glob, hashlib, json, math, random, re, shutil, time, warnings, copy
    from collections import defaultdict
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import dataclass, field, asdict, replace
    from pathlib import Path

    import numpy as np
    import pandas as pd
    import soundfile as sf
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from sklearn.metrics import roc_auc_score

    ON_KAGGLE = os.path.exists("/kaggle/input")
    TEST_MODE = os.environ.get("BIRDCLEF_TEST_MODE") == "1"   # synthetic test harness only
    warnings.filterwarnings("ignore", category=UserWarning)
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 30)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    N_GPU = torch.cuda.device_count()
    print(f"python {sys.version.split()[0]} | torch {torch.__version__} | device {DEVICE} | GPUs {N_GPU}")
    for i in range(N_GPU):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name}, {p.total_memory / 1e9:.1f} GB")
    print(f"CPU cores: {os.cpu_count()}")
    if ON_KAGGLE:
        print("inputs attached:", sorted(os.listdir("/kaggle/input")))

def stage_03():
    global CFG, Config, PILOT_FOCAL_PER_CLASS, VARIANTS
    # ── Stage 0b · Configuration ───────────────────────────────────────────────────
    # Each value has a source tag (see the table above). Change values here only.

    @dataclass
    class Config:
        # ---------------- run control ----------------
        run_name: str = "protoself_v2"
        seed: int = 42
        pilot: bool = True            # True = small end-to-end check (~20-40 min). Set False for the real run.
        stop_after: str = ""          # "" = run everything; or a stage name, e.g. "6_base", to end a session cleanly
        resume_from: str = ""         # folder of a previous run's output (attached as input), to continue from it

        # ---------------- audio ----------------
        sr: int = 32000
        win_s: int = 5

        # ---------------- split ----------------
        n_folds: int = 5                     # [ours] cross-validation folds over labeled soundscape sessions
        focal_test_frac: float = 0.10        # focal files held out for the focal test
        rare_clips: int = 10                 # [Y284] classes with <= 10 focal files are never held out
        train_windows_per_file: int = 2      # focal training windows per file, spread evenly
        eval_windows_per_file: int = 6       # focal test windows per file (clip score = max over windows)

        # ---------------- AudioProtoPNet  [APN] ----------------
        apn_model_id: str = "DBD-research-group/AudioProtoPNet-5-BirdSet-XCL"
        apn_n_fft: int = 2048
        apn_hop: int = 256
        apn_n_mels: int = 256
        apn_top_db: float = 80.0
        apn_mean: float = -13.369
        apn_std: float = 13.162

        # ---------------- training  [APN] ----------------
        batch_size: int = 64                 # [APN]
        lr_prototypes: float = 0.005         # [v1] 10x below the paper's 0.05: we fine-tune existing prototypes
        lr_heads: float = 5e-4               # [APN]
        weight_decay: float = 1e-4           # [APN]
        warmup_frac: float = 0.05            # [APN]
        ortho_lambda: float = 1.0            # [APN]
        asl_gamma_neg: float = 4.0           # [ASL]
        asl_gamma_pos: float = 1.0
        asl_clip: float = 0.05
        base_epochs: int = 5                 # same as v1's A0
        variants: tuple = ("V0", "V1", "V2", "V3", "V4", "V5", "V6")

        # ---------------- soundscape fine-tuning per fold  [ours] ----------------
        ft_epochs: int = 8
        ft_lss_repeat: int = 4               # labeled soundscape windows are repeated 4x per epoch (they are few)
        focal_replay_windows: int = 4000     # cached focal windows mixed in, so focal knowledge is kept

        # ---------------- noise augmentation (V5, V6)  [ours] ----------------
        noise_pool_files: int = 400          # unlabeled soundscape files screened for bird-free windows
        noise_bank_size: int = 1500          # the most bird-free windows (lowest AudioProtoPNet bird score) are kept
        aug_prob: float = 0.8                # share of training clips that get augmented
        aug_snr_db: tuple = (-3.0, 12.0)     # bird-to-noise ratio of the mix (lower = bird further away)
        aug_lowpass_prob: float = 0.5        # distant birds lose their high frequencies
        aug_lowpass_hz: tuple = (3000.0, 10000.0)

        # ---------------- adapter (V4, V6)  [ADP] ----------------
        adapter_dim: int = 128

        # ---------------- post-processing  [ours, fixed in advance] ----------------
        smooth_weights: tuple = (0.25, 0.5, 0.25)   # previous / this / next window
        file_boost: float = 0.3                     # score = 0.7 * window score + 0.3 * max over the file

        # ---------------- evaluation ----------------
        n_boot: int = 1000
        workers: int = 4                     # Kaggle has 4 CPU cores


    # What each variant changes. n_bg = background prototypes, J = prototypes per bird.
    VARIANTS = {
        "V0": dict(name="V0 baseline (= v1's A0)", J=5, n_bg=5, freeze_apn=False, adapter=False, aug=False),
        "V1": dict(name="V1 20 background prototypes", J=5, n_bg=20, freeze_apn=False, adapter=False, aug=False),
        "V2": dict(name="V2 10 prototypes per bird", J=10, n_bg=5, freeze_apn=False, adapter=False, aug=False),
        "V3": dict(name="V3 APN prototypes frozen", J=5, n_bg=5, freeze_apn=True, adapter=False, aug=False),
        "V4": dict(name="V4 adapter on embedding", J=5, n_bg=5, freeze_apn=False, adapter=True, aug=False),
        "V5": dict(name="V5 noise augmentation", J=5, n_bg=5, freeze_apn=False, adapter=False, aug=True),
        "V6": dict(name="V6 combined (V1+V4+V5)", J=5, n_bg=20, freeze_apn=False, adapter=True, aug=True),
    }

    CFG = Config()
    if os.environ.get("BIRDCLEF_CFG"):
        CFG = replace(CFG, **json.loads(os.environ["BIRDCLEF_CFG"]))
    if TEST_MODE:
        CFG = replace(CFG, pilot=True, workers=0, batch_size=8, base_epochs=1, ft_epochs=2, n_boot=50,
                      eval_windows_per_file=2, focal_replay_windows=40, noise_pool_files=4, noise_bank_size=20,
                      adapter_dim=16)
    elif CFG.pilot:
        CFG = replace(CFG, base_epochs=1, ft_epochs=2, n_boot=200, focal_replay_windows=500,
                      noise_pool_files=40, noise_bank_size=200)
    if os.environ.get("BIRDCLEF_CFG"):   # optional JSON overrides (used by the test harness)
        CFG = replace(CFG, **json.loads(os.environ["BIRDCLEF_CFG"]))
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in CFG.variants}

    PILOT_FOCAL_PER_CLASS = 6 if CFG.pilot else None
    print(json.dumps(asdict(CFG), indent=1, default=str)[:3000])
    print(pd.DataFrame(VARIANTS).T.to_string())

def stage_04():
    global COMP, OUT, RUN, RUN_RECORD_PATH, STAGE_ORDER, Stage, _input_tree, dst, f, find_competition_dir, n, run_stage, save_run, src, sub
    # ── Stage 0c · Paths, resume and run record ────────────────────────────────────

    def _input_tree(max_depth=3):
        """Short listing of /kaggle/input, for error messages."""
        out = []
        for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
            depth = root.count(os.sep) - "/kaggle/input".count(os.sep)
            if depth >= max_depth:
                dirs[:] = []
                continue
            dirs[:] = [d for d in dirs if d not in ("train_audio", "train_soundscapes", "test_soundscapes")]
            out.append(f"{root}: {sorted(files)[:6]}")
        return "\n".join(out[:40])


    def find_competition_dir():
        for p in (os.environ.get("BIRDCLEF_DATA"), "/kaggle/input/competitions/birdclef-2026",
                  "/kaggle/input/birdclef-2026", "data/birdclef-2026"):
            if p and Path(p, "taxonomy.csv").exists():
                return Path(p)
        # Kaggle has changed its input mount points over time: look for the files themselves
        for root, dirs, files in os.walk("/kaggle/input", followlinks=True):
            dirs[:] = [d for d in dirs if d not in ("train_audio", "train_soundscapes", "test_soundscapes")]
            if {"taxonomy.csv", "train.csv", "sample_submission.csv"} <= set(files):
                return Path(root)
        raise FileNotFoundError(
            "Competition data not found. In the right-hand panel: Add Input -> Competitions -> 'BirdCLEF+ 2026' "
            "(you must have joined the competition / accepted its rules). Currently attached:\n" + _input_tree())


    COMP = find_competition_dir()
    OUT = Path(os.environ.get("BIRDCLEF_OUT", "/kaggle/working/protoself_v2" if ON_KAGGLE else "protoself_v2"))
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("cache", "models", "reports"):
        (OUT / sub).mkdir(exist_ok=True)

    # Resume: copy a previous session's outputs (attached as a dataset) so finished stages are skipped.
    if CFG.resume_from and Path(CFG.resume_from).exists():
        src = Path(CFG.resume_from)
        n = 0
        for f in src.rglob("*"):
            if f.is_file():
                dst = OUT / f.relative_to(src)
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)
                    n += 1
        print(f"resumed: copied {n} files from {src}")


    RUN_RECORD_PATH = OUT / "reports" / "run_record.json"
    RUN = json.loads(RUN_RECORD_PATH.read_text()) if RUN_RECORD_PATH.exists() else {}
    RUN.setdefault("config", asdict(CFG))
    RUN.setdefault("stage_seconds", {})
    RUN["environment"] = {
        "python": sys.version.split()[0], "torch": torch.__version__, "device": str(DEVICE),
        "gpu": torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else None,
        "numpy": np.__version__, "pandas": pd.__version__,
    }


    def save_run():
        RUN_RECORD_PATH.write_text(json.dumps(RUN, indent=1, default=str))


    STAGE_ORDER = ["1_metadata", "2_split", "3_windows", "4_model", "5_caches", "6_base", "7_folds", "8_focal", "9_eval"]


    def run_stage(name):
        """False for stages after CFG.stop_after, so a session can end cleanly (Kaggle loses a version's outputs
        if a Save & Run All exceeds 12 hours)."""
        if CFG.stop_after and STAGE_ORDER.index(name) > STAGE_ORDER.index(CFG.stop_after):
            print(f"[{name}] skipped: this session stops after {CFG.stop_after}")
            return False
        return True


    class Stage:
        """Times a stage, records it, and prints a header. Usage: with Stage("perch"): ..."""
        def __init__(self, name):
            self.name = name

        def __enter__(self):
            self.t = time.time()
            if DEVICE.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            print(f"\n===== {self.name} =====")
            return self

        def __exit__(self, *exc):
            dt = time.time() - self.t
            RUN["stage_seconds"][self.name] = round(RUN["stage_seconds"].get(self.name, 0) + dt, 1)
            if DEVICE.type == "cuda":
                RUN.setdefault("peak_gpu_gb", {})[self.name] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
            save_run()
            print(f"----- {self.name}: {dt / 60:.1f} min -----")


    save_run()
    print("competition data:", COMP)
    print("outputs:", OUT)

def stage_05():
    global LogMel, N, SR, WIN, done_mask, macro_auc, mel_filters, open_memmap, read_audio, resample_poly, seed_all, show, sigmoid_np, stable_hash
    # ── Stage 0d · Shared helpers: audio reading, metrics, array caches, log-mel ─────
    from scipy.signal import resample_poly

    SR, WIN = CFG.sr, CFG.win_s
    N = SR * WIN   # samples per 5 s window


    def seed_all(seed):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


    def read_audio(path, start_s=0.0, dur_s=None):
        """Mono float32 at 32 kHz. Seeks inside the file, so long recordings are never fully decoded.
        With dur_s, the result is zero-padded / trimmed to exactly dur_s seconds."""
        with sf.SoundFile(str(path)) as f:
            fsr = f.samplerate
            start = int(round(start_s * fsr))
            if start > 0:
                f.seek(min(start, max(f.frames - 1, 0)))
            frames = -1 if dur_s is None else int(round(dur_s * fsr))
            x = f.read(frames, dtype="float32", always_2d=True)
        x = x.mean(1)
        if fsr != SR:
            g = math.gcd(fsr, SR)
            x = resample_poly(x, SR // g, fsr // g).astype(np.float32)
        if dur_s is not None:
            n = int(round(dur_s * SR))
            x = np.pad(x[:n], (0, max(0, n - len(x))))
        return np.ascontiguousarray(x, dtype=np.float32)


    def macro_auc(y, s, classes_mask=None):
        """Mean ROC-AUC over classes having >= 1 positive and >= 1 negative (the competition skips classes
        without positives). Returns (mean, per-class array with NaN for skipped classes)."""
        y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
        per = np.full(y.shape[1], np.nan)
        pos = y.sum(0)
        ok = (pos > 0) & (pos < len(y))
        if classes_mask is not None:
            ok &= np.asarray(classes_mask, bool)
        for c in np.flatnonzero(ok):
            per[c] = roc_auc_score(y[:, c], s[:, c])
        return (float(np.nanmean(per)) if np.isfinite(per).any() else float("nan")), per


    def sigmoid_np(x):
        x = np.asarray(x, np.float32)
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40, 40)))


    def open_memmap(name, shape, dtype=np.float16):
        """Disk-backed array under OUT/cache that survives a restart (and can be resumed)."""
        path = OUT / "cache" / f"{name}.npy"
        if path.exists():
            arr = np.load(path, mmap_mode="r+")
            if tuple(arr.shape) == tuple(shape):
                return arr
            print(f"{name}: shape changed {arr.shape} -> {shape}, recreating")
        return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=tuple(shape))


    def done_mask(name, n):
        path = OUT / "cache" / f"{name}_done.npy"
        return (np.load(path) if path.exists() and np.load(path).shape == (n,) else np.zeros(n, bool)), path


    def stable_hash(obj):
        return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:12]


    def mel_filters(sr, n_fft, n_mels, f_min, f_max):
        """HTK triangular mel filterbank without area normalisation [n_fft//2+1, n_mels]
        (same as torchaudio.transforms.MelScale defaults; adapted from [Y284] model.mel_filters)."""
        mel = np.linspace(*(2595 * np.log10(1 + np.array([f_min, f_max]) / 700)), n_mels + 2)
        hz = 700 * (10 ** (mel / 2595) - 1)
        freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)[:, None]
        lo, mid, hi = hz[:-2], hz[1:-1], hz[2:]
        return np.clip(np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, None).astype(np.float32)


    class LogMel(nn.Module):
        """[B, samples] -> [B, 1, mels, frames] power-dB log-mel with an 80 dB floor below each clip's max.
        norm="standard": per-clip standardisation [Y284 LogMel].
        norm=(mean, std): fixed normalisation, used for AudioProtoPNet [APN processing_protonet.py]."""

        def __init__(self, n_fft, hop, n_mels, f_min, f_max, top_db=80.0, norm="standard", trim=True):
            super().__init__()
            self.n_fft, self.hop, self.top_db, self.norm, self.trim = n_fft, hop, top_db, norm, trim
            self.register_buffer("window", torch.hann_window(n_fft), persistent=False)
            self.register_buffer("filters", torch.from_numpy(mel_filters(SR, n_fft, n_mels, f_min, f_max)),
                                 persistent=False)

        def forward(self, wave):
            spec = torch.stft(wave.float(), self.n_fft, self.hop, window=self.window, return_complex=True).abs() ** 2
            if self.trim:   # one frame per hop of input, so 5 s -> 160 frames at hop 1000 [Y284]
                spec = spec[..., : wave.shape[-1] // self.hop]
            db = 10 * torch.log10((spec.transpose(1, 2) @ self.filters).clamp_min(1e-10)).transpose(1, 2)
            db = torch.maximum(db, db.amax((1, 2), keepdim=True) - self.top_db)
            if self.norm == "standard":
                db = (db - db.mean((1, 2), keepdim=True)) / (db.std((1, 2), keepdim=True) + 1e-6)
            else:
                db = (db - self.norm[0]) / self.norm[1]
            return db.unsqueeze(1)


    def show(df, n=40):
        """Print a dataframe compactly (works the same in a notebook and a script)."""
        print(df.head(n).to_string())

# ## Stage 1 · Read the data files and fix known problems
# 
# What we read and what we fix:
# 
# * `sample_submission.csv` gives the **official order of the 234 classes**. Every array in this notebook uses that order.
# * `taxonomy.csv` gives each class's animal group (birds, amphibians, insects, mammals, reptile).
# * `train.csv` has one row per focal recording. `secondary_labels` is a text list such as `"['grekis', 'whtdov']"`; we parse it safely and drop codes that are not among the 234 classes.
# * `train_soundscapes_labels.csv` lists every labeled 5 s window **twice** (EDA: 1,478 rows, 739 distinct windows). We merge rows with the same file, start and end, and take the union of their labels. Times may be written as `00:00:05`; we convert them to seconds.
# * Soundscape file names encode the site, date and hour, e.g. `BC2026_Train_0055_S22_20220219_200000.ogg` → site `S22`, date `20220219`, hour `20`.
# 
# The cell ends with a check against the EDA numbers. A mismatch is printed as a warning, not an error, because the dataset may differ from the exported EDA snapshot.
def stage_07():
    global C, CIDX, CLASSES, NAME, SCAPE_RE, SCI, TAXON, bad_len, checks, focal, lss, lss_raw, meta, parse_list, parse_scape_name, sample_sub, scape_files, scapes, tax, taxonomy, to_seconds, unknown
    # ── Stage 1 · Metadata ─────────────────────────────────────────────────────────
    SCAPE_RE = re.compile(r"_(?P<site>S\d+)_(?P<date>\d{8})_(?P<time>\d{6})")


    def parse_scape_name(name):
        m = SCAPE_RE.search(Path(name).stem)
        if not m:
            return "UNK", "00000000", -1
        return m["site"], m["date"], int(m["time"][:2])


    def to_seconds(v):
        s = str(v).strip()
        return pd.to_timedelta(s).total_seconds() if ":" in s else float(s)


    def parse_list(s):
        if isinstance(s, (list, tuple)):
            return list(s)
        if not isinstance(s, str) or not s.strip():
            return []
        try:
            v = ast.literal_eval(s)
            return [str(x) for x in v] if isinstance(v, (list, tuple)) else [str(v)]
        except (ValueError, SyntaxError):
            return [t.strip() for t in re.split(r"[;,\s]+", s.strip("[]")) if t.strip()]


    with Stage("1_metadata"):
        sample_sub = pd.read_csv(COMP / "sample_submission.csv")
        CLASSES = [str(c) for c in sample_sub.columns[1:]]
        C = len(CLASSES)
        CIDX = {c: i for i, c in enumerate(CLASSES)}

        taxonomy = pd.read_csv(COMP / "taxonomy.csv")
        taxonomy["primary_label"] = taxonomy["primary_label"].astype(str)
        tax = taxonomy.set_index("primary_label").reindex(CLASSES)
        TAXON = tax["class_name"].fillna("Unknown").to_numpy()   # animal group of each class, in class order
        NAME = tax["common_name"].fillna(pd.Series(CLASSES, index=CLASSES)).to_numpy()
        SCI = tax["scientific_name"].fillna("").to_numpy()

        # focal recordings
        focal = pd.read_csv(COMP / "train.csv")
        focal["primary_label"] = focal["primary_label"].astype(str)
        focal["secondary"] = focal["secondary_labels"].map(parse_list).map(
            lambda v: [c for c in dict.fromkeys(v) if c in CIDX])
        focal = focal[focal["primary_label"].isin(CIDX)].reset_index(drop=True)
        focal["secondary"] = [[c for c in s if c != p] for s, p in zip(focal["secondary"], focal["primary_label"])]
        focal["path"] = [str(COMP / "train_audio" / f) for f in focal["filename"]]

        # labeled soundscape windows: de-duplicate (each window appears twice in the raw CSV)
        lss_raw = pd.read_csv(COMP / "train_soundscapes_labels.csv")
        lss_raw["start_s"] = lss_raw["start"].map(to_seconds).round().astype(int)
        lss_raw["end_s"] = lss_raw["end"].map(to_seconds).round().astype(int)
        lss_raw["labels"] = lss_raw["primary_label"].astype(str).map(
            lambda s: [t.strip() for t in s.split(";") if t.strip()])
        lss = (lss_raw.groupby(["filename", "start_s", "end_s"])["labels"]
               .agg(lambda col: sorted(set().union(*map(set, col)))).reset_index())
        unknown = sorted({c for v in lss["labels"] for c in v} - set(CIDX))
        lss["labels"] = lss["labels"].map(lambda v: [c for c in v if c in CIDX])
        bad_len = int(((lss["end_s"] - lss["start_s"]) != WIN).sum())
        meta = lss["filename"].map(parse_scape_name)
        lss["site"], lss["date"], lss["hour"] = zip(*meta)
        lss["group"] = lss["site"] + "_" + lss["date"]          # recording session = site + date [HO §9]

        # all training soundscapes
        scape_files = sorted(p.name for p in (COMP / "train_soundscapes").glob("*.ogg"))
        scapes = pd.DataFrame({"filename": scape_files})
        meta = scapes["filename"].map(parse_scape_name)
        scapes["site"], scapes["date"], scapes["hour"] = zip(*meta)
        scapes["group"] = scapes["site"] + "_" + scapes["date"]
        scapes["labeled"] = scapes["filename"].isin(set(lss["filename"]))
        scapes["path"] = [str(COMP / "train_soundscapes" / f) for f in scapes["filename"]]

        checks = pd.DataFrame([
            ("classes (sample_submission)", C, 234),
            ("focal recordings", len(focal), 35549),
            ("soundscape files", len(scapes), 10658),
            ("soundscape files with labels", scapes["labeled"].sum(), 66),
            ("raw soundscape label rows", len(lss_raw), 1478),
            ("distinct labeled 5 s windows", len(lss), 739),
            ("windows not exactly 5 s long", bad_len, 0),
            ("label codes not among the 234 classes", len(unknown), 0),
        ], columns=["check", "found", "EDA snapshot"])
        checks["match"] = checks["found"] == checks["EDA snapshot"]
        show(checks)
        if not checks["match"].all() and not TEST_MODE:
            print("WARNING: some numbers differ from the EDA snapshot. Read the table above before continuing.")
        print("\nanimal groups:", dict(pd.Series(TAXON).value_counts()))
        RUN["data_checks"] = checks.astype(str).to_dict("records")

# ## Stage 2 · Split: 5 folds over soundscape sessions, plus a focal test set
# 
# - **Labeled soundscapes:** each recording session (site + date) goes to exactly one of 5 folds. Sessions with rare species are placed first, spreading the species across folds. Each fold is tested once by models trained on the other 4.
# - **Focal clips:** 10% of the files of each species are held out as the focal test. Species with ≤ 10 files stay in training [Y284].
# - **Unlabeled soundscapes** are used only as the noise source for augmentation. Files from any labeled session are excluded, so no test audio leaks into training.
def stage_09():
    global SPLIT, all_birds, cap, file_fold, focal_test_split, focal_used, fold_tab, fpart, group_fold, idx, keep, kfold_groups, lab, labeled_groups, n_pool_all, p, pool, rng, split_path
    # ── Stage 2 · Split ────────────────────────────────────────────────────────────

    def kfold_groups(lss, k, seed):
        """Assign each recording session (group) to one of k folds. Sessions with rare classes go first; each goes to
        the fold with the largest (shortfall of windows + 0.5 * share of the session's classes the fold lacks)."""
        rng = np.random.default_rng(seed)
        g = lss.groupby("group").agg(n=("labels", "size"), classes=("labels", lambda col: set().union(*map(set, col))))
        n_groups_with = defaultdict(int)
        for cs in g["classes"]:
            for c in cs:
                n_groups_with[c] += 1
        g["rarity"] = [sum(1.0 / n_groups_with[c] for c in cs) for cs in g["classes"]]
        g["tie"] = rng.random(len(g))
        target = g["n"].sum() / k
        size, seen, out = [0] * k, [set() for _ in range(k)], {}
        for grp in g.sort_values(["rarity", "tie"], ascending=False).index:
            cs, n = g.at[grp, "classes"], g.at[grp, "n"]
            score = [(target - size[f]) / max(target, 1) + 0.5 * len(cs - seen[f]) / max(len(cs), 1) for f in range(k)]
            f = int(np.argmax(score))
            out[grp] = f
            size[f] += n
            seen[f] |= cs
        return out


    def focal_test_split(focal, seed):
        rng = np.random.default_rng(seed)
        part = pd.Series("train", index=focal.index)
        for lab, idx in focal.groupby("primary_label").groups.items():
            idx = np.array(idx)
            if len(idx) <= CFG.rare_clips:
                continue
            idx = rng.permutation(idx)
            part[idx[:max(1, int(round(len(idx) * CFG.focal_test_frac)))]] = "test"
        return part


    if run_stage("2_split"):
        with Stage("2_split"):
            split_path = OUT / "reports" / "split.json"
            if split_path.exists():
                SPLIT = json.loads(split_path.read_text())
                print("re-using saved split", SPLIT["hash"])
            else:
                group_fold = kfold_groups(lss, CFG.n_folds, CFG.seed)
                fpart = focal_test_split(focal, CFG.seed)
                if PILOT_FOCAL_PER_CLASS:   # pilot: shrink every part, keep the class balance
                    rng = np.random.default_rng(CFG.seed)
                    keep = []
                    for (lab, p), idx in focal.groupby([focal["primary_label"], fpart]).groups.items():
                        cap = PILOT_FOCAL_PER_CLASS if p == "train" else 2
                        keep.extend(rng.permutation(np.array(idx))[:cap])
                    fpart = fpart[sorted(keep)]
                SPLIT = {"lss_fold": {g: int(f) for g, f in group_fold.items()},
                         "focal": {focal.at[i, "filename"]: p for i, p in fpart.items()},
                         "seed": CFG.seed, "pilot": CFG.pilot, "n_folds": CFG.n_folds}
                SPLIT["hash"] = stable_hash(SPLIT)
                split_path.write_text(json.dumps(SPLIT, indent=1))
            RUN["split_hash"] = SPLIT["hash"]

            lss["fold"] = lss["group"].map(SPLIT["lss_fold"]).astype(int)
            focal["part"] = focal["filename"].map(SPLIT["focal"])
            focal_used = focal[focal["part"].notna()].reset_index(drop=True)
            file_fold = lss.drop_duplicates("filename").set_index("filename")["fold"]
            scapes["fold"] = scapes["filename"].map(file_fold)            # NaN = no labels at all

            # noise source: unlabeled files from sessions that have no labeled file at all
            labeled_groups = set(lss["group"])
            pool = scapes[~scapes["labeled"] & ~scapes["group"].isin(labeled_groups)]
            n_pool_all = len(pool)
            if CFG.noise_pool_files and len(pool) > CFG.noise_pool_files:
                pool = pool.sample(CFG.noise_pool_files, random_state=CFG.seed)
            pool = pool.sort_values("filename").reset_index(drop=True)
            print(f"noise source: {len(pool)} unlabeled files used ({n_pool_all} eligible; files from labeled "
                  f"sessions excluded)")

            fold_tab = pd.DataFrame({
                f"fold {f}": {"sessions": lss.loc[lss.fold == f, "group"].nunique(),
                              "files": lss.loc[lss.fold == f, "filename"].nunique(),
                              "labeled windows": int((lss.fold == f).sum()),
                              "bird species present": len({c for v in lss.loc[lss.fold == f, "labels"] for c in v
                                                           if TAXON[CIDX[c]] == "Aves"})}
                for f in range(CFG.n_folds)})
            show(fold_tab)
            all_birds = {c for v in lss["labels"] for c in v if TAXON[CIDX[c]] == "Aves"}
            print(f"\nbird species in labeled soundscapes (all folds together): {len(all_birds)}  "
                  f"(v1's test had 14)")
            print("focal files:", focal_used["part"].value_counts().to_dict())
            RUN["folds"] = fold_tab.to_dict()

# ## Stage 3 · Windows and targets (birds only)
# 
# Every 5-second window becomes one row. The targets have one column per bird species, plus a last column for "no bird".
# - **Focal clips:** 2 windows per training file and 6 per test file. The clip-level score is the maximum over its windows.
# - **Labeled soundscape files:** all 12 windows are kept. Smoothing needs the neighbouring windows, but only the windows with expert labels are scored.
def stage_11():
    global BIDX, BIRD, BIRD_CODES, FIDX, FOCAL_COUNTS, FOCAL_EVAL, FOLD, F_PRIMARY, F_SECOND, KIND, M, NB, NW, ROWS, W, Y, _, audio_seconds, birds, cap, dur, dur_path, ex, f, fb, i, is_focal, k, kind, ks, lab_windows, lss_key, n, r, rows, secs, todo, yl
    # ── Stage 3 · Windows and targets (birds only) ──────────────────────────────────

    def audio_seconds(path):
        try:
            i = sf.info(path)
            return i.frames / i.samplerate
        except Exception:
            return float("nan")


    BIRD = np.flatnonzero(TAXON == "Aves")             # positions of bird classes among the 234
    NB = len(BIRD)                                     # number of bird classes; column NB = "no bird"
    BIRD_CODES = [CLASSES[i] for i in BIRD]
    BIDX = {c: j for j, c in enumerate(BIRD_CODES)}

    if run_stage("3_windows"):
        with Stage("3_windows"):
            fb = focal_used[focal_used["primary_label"].isin(BIDX)].reset_index(drop=True)
            dur_path = OUT / "cache" / "focal_durations.csv"
            dur = pd.read_csv(dur_path) if dur_path.exists() else pd.DataFrame(columns=["filename", "seconds"])
            todo = sorted(set(fb["filename"]) - set(dur["filename"]))
            if todo:
                with ThreadPoolExecutor(16) as ex:
                    secs = list(ex.map(audio_seconds, [str(COMP / "train_audio" / f) for f in todo]))
                dur = pd.concat([dur, pd.DataFrame({"filename": todo, "seconds": secs})], ignore_index=True)
                dur.to_csv(dur_path, index=False)
            fb["seconds"] = fb["filename"].map(dict(zip(dur["filename"], dur["seconds"])))
            fb = fb[fb["seconds"].notna()].reset_index(drop=True)

            rows = []
            for i, r in fb.iterrows():
                n = max(1, int(np.floor(r.seconds / WIN + 0.5)))
                cap = CFG.train_windows_per_file if r.part == "train" else CFG.eval_windows_per_file
                ks = np.unique(np.linspace(0, n - 1, min(cap, n)).round().astype(int))
                rows += [("focal", r.filename, r.path, int(k * WIN), r.part, i, -1) for k in ks]
            lab_windows = set(zip(lss["filename"], lss["start_s"]))
            for _, r in scapes[scapes["labeled"]].iterrows():
                for k in range(60 // WIN):
                    kind = "lss" if (r.filename, k * WIN) in lab_windows else "lss_unl"
                    rows.append((kind, r.filename, r.path, k * WIN, "lss", -1, int(r.fold)))
            for _, r in pool.iterrows():
                rows += [("pool", r.filename, r.path, k * WIN, "pool", -1, -1) for k in range(60 // WIN)]
            W = pd.DataFrame(rows, columns=["kind", "filename", "path", "start_s", "part", "focal_idx", "fold"])
            NW = len(W)
            KIND, FIDX, FOLD = W["kind"].to_numpy(), W["focal_idx"].to_numpy(), W["fold"].to_numpy()

            # targets [NW, NB + 1] and masks (1 = use in the loss)
            Y = np.zeros((NW, NB + 1), np.float32)
            M = np.ones((NW, NB + 1), np.float32)
            lss_key = {(f, s): v for f, s, v in zip(lss["filename"], lss["start_s"], lss["labels"])}
            for r in np.flatnonzero(KIND == "lss"):
                birds = [BIDX[c] for c in lss_key[(W.at[r, "filename"], W.at[r, "start_s"])] if c in BIDX]
                Y[r, birds] = 1
                Y[r, NB] = 0 if birds else 1
            F_PRIMARY = fb["primary_label"].map(BIDX).to_numpy()
            F_SECOND = [[BIDX[c] for c in s if c in BIDX] for s in fb["secondary"]]
            for r in np.flatnonzero(KIND == "focal"):
                f = FIDX[r]
                Y[r, F_PRIMARY[f]] = 1
                M[r, F_SECOND[f]] = 0          # secondary birds: unknown whether audible in this window
                M[r, NB] = 0
            M[(KIND == "pool") | (KIND == "lss_unl")] = 0

            is_focal = KIND == "focal"
            ROWS = {
                "train": np.flatnonzero(is_focal & (W.part == "train").to_numpy()),
                "focal_test": np.flatnonzero(is_focal & (W.part == "test").to_numpy()),
                "lss": np.flatnonzero(KIND == "lss"),                                  # labeled windows (scored)
                "lss_files": np.flatnonzero((KIND == "lss") | (KIND == "lss_unl")),   # all windows of labeled files
                "pool": np.flatnonzero(KIND == "pool"),
            }
            FOCAL_COUNTS = focal["primary_label"].value_counts()
            FOCAL_EVAL = np.array([FOCAL_COUNTS.get(c, 0) > CFG.rare_clips for c in BIRD_CODES])   # [Y284] rule
            show(pd.Series({k: len(v) for k, v in ROWS.items()}, name="windows").to_frame())
            yl = Y[ROWS["lss"], :NB]
            print(f"{NB} bird classes; bird species scoreable in the soundscape cross-validation: "
                  f"{int(((yl.sum(0) > 0) & (yl.sum(0) < len(yl))).sum())}")
            RUN["windows"] = {k: int(len(v)) for k, v in ROWS.items()}
            RUN["n_bird_classes"] = int(NB)

# ## Stage 4 · Model
# 
# - **Frozen AudioProtoPNet backbone:** audio → log-mel → ConvNeXt-B → a feature map of about 8 × 20 patches, each a vector of 1,024 numbers [APN].
# - **Prototype head, one per variant:**
#   - J prototypes per bird species, plus `n_bg` background prototypes.
#   - Each prototype is compared with every patch by cosine similarity, and the best match is kept.
#   - A non-negative weighted sum plus a bias gives one logit per bird, plus one for "no bird".
# - **Prototype initialisation:**
#   - Birds AudioProtoPNet knows start from its 5 learned prototypes.
#   - Extra prototypes (J = 10), unknown birds and background prototypes start from real patches of training windows.
# - **Adapter (V4, V6):** a 1×1 bottleneck (1024 → 128 → 1024) with a residual connection, so it starts as "change nothing" [ADP].
# - **V3:** the rows of the prototype matrix that came from AudioProtoPNet get no gradient.
def stage_13():
    global APN_COLS, APN_HEAD, APN_IDX, APN_MAPPED, BG_MAX, D, DATA_VECS, DIST, FEAT, FP32_REDO, FeatureNet, FileWindows, J_MAX, ModelClass, PV, ProtoHead, TYP, WindowItems, amp_ctx, apn, apn_scores, asl_masked, batches_by_file, bg_rows, build_head, dist2, f, feat_net, features, fr, head_loss, i, id2label, init, k, lab2id, load_apn, make_init, make_optimizer, need, p_, partial, pick, r, rng, rr, rs, s, simm, tr, typ, unknown, v, x
    from functools import partial
    from birdclef.models.v2.prototype import ProtoHead as ModelClass
    ProtoHead = partial(ModelClass, n_birds=NB)
    # ── Stage 4 · Model: frozen AudioProtoPNet backbone + one prototype head per variant ──

    def load_apn():
        """(model, id2label). Official checkpoint with its remote code [APN].
        AudioProtoPNet's code predates transformers v5 (it never calls post_init()), so the normal from_pretrained
        can fail on new Kaggle images; then the network is built and the weight file loaded by hand."""
        if os.environ.get("BIRDCLEF_FAKE_APN"):          # synthetic test harness only
            class _Cfg:
                pass

            class _Backbone(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.conv = nn.Conv2d(1, 64, 32, stride=32)

                def forward(self, x, *a):
                    return (torch.relu(self.conv(x)),)

            class _Model(nn.Module):
                def __init__(self):
                    super().__init__()
                    self.backbone = _Backbone()

            class _Head(nn.Module):
                def __init__(self, n):
                    super().__init__()
                    self.prototype_vectors = nn.Parameter(torch.rand(n * 5, 64, 1, 1))
                    self.fc = nn.Linear(64, n)

                def forward(self, f, *a):
                    return self.fc(f.mean((2, 3))), None

            class _APN(nn.Module):
                def __init__(self, labels):
                    super().__init__()
                    self.model, self.head = _Model(), _Head(len(labels))
                    self.config = _Cfg()
                    self.config.id2label = dict(enumerate(labels))
            m = _APN(BIRD_CODES[: max(1, NB - 3)] + ["xxx1", "xxx2"])
            return m, m.config.id2label

        from huggingface_hub import snapshot_download
        from transformers import AutoConfig
        from transformers.dynamic_module_utils import get_class_from_dynamic_module

        path = snapshot_download(CFG.apn_model_id)
        config = AutoConfig.from_pretrained(path, trust_remote_code=True)
        ref = (getattr(config, "auto_map", {}) or {}).get("AutoModelForSequenceClassification",
                                                           "modeling_protonet.AudioProtoNetForSequenceClassification")
        cls = get_class_from_dynamic_module(ref, path)
        try:   # attempt 1: give the old class the attribute transformers v5 expects, then load normally
            if not hasattr(cls, "all_tied_weights_keys"):
                cls.all_tied_weights_keys = {}
            m = cls.from_pretrained(path, config=config, trust_remote_code=True)
            print("AudioProtoPNet loaded with from_pretrained")
        except Exception as e:   # attempt 2: build the network and load the weight file by hand
            print(f"from_pretrained failed ({type(e).__name__}: {str(e)[:120]}); loading weights manually")
            m = cls(config)
            files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
            if files:
                from safetensors.torch import load_file
                sd = {}
                for f in files:
                    sd.update(load_file(f))
            else:
                sd = torch.load(sorted(glob.glob(os.path.join(path, "*.bin")))[0], map_location="cpu", weights_only=True)
            missing, unexpected = m.load_state_dict(sd, strict=False)
            print(f"weights loaded: {len(sd)} tensors, {len(missing)} missing, {len(unexpected)} unexpected")
            if len(missing) > 5:
                raise RuntimeError(f"too many missing weights, e.g. {missing[:5]}") from e
        m.eval()
        return m, {int(k): str(v) for k, v in m.config.id2label.items()}


    class FeatureNet(nn.Module):
        """Waveform -> AudioProtoPNet log-mel [APN] -> frozen ConvNeXt feature map [B, D, h, w]."""

        def __init__(self, backbone):
            super().__init__()
            self.mel = LogMel(CFG.apn_n_fft, CFG.apn_hop, CFG.apn_n_mels, 0.0, SR / 2, CFG.apn_top_db,
                              norm=(CFG.apn_mean, CFG.apn_std), trim=False)
            self.backbone = backbone

        def forward(self, wave):
            return self.backbone(self.mel(wave))[0]






    def asl_masked(logits, y, m):
        """[ASL] asymmetric loss (APN code defaults), masked; sum over classes, mean over samples."""
        xp = torch.sigmoid(logits.float())
        xn = (1 - xp + CFG.asl_clip).clamp(max=1) if CFG.asl_clip > 0 else 1 - xp
        lp = y * torch.log(xp.clamp(min=1e-8))
        ln = (1 - y) * torch.log(xn.clamp(min=1e-8))
        pt = xp * y + xn * (1 - y)
        gamma = CFG.asl_gamma_pos * y + CFG.asl_gamma_neg * (1 - y)
        return ((-(lp + ln) * (1 - pt) ** gamma) * m).sum() / max(len(y), 1)


    # ---------------- audio loading ----------------
    class FileWindows(Dataset):
        """One item per file: (row numbers, [k, N] windows); a file is decoded once (or read by seeking if long)."""

        def __init__(self, rows):
            sub = W.loc[np.asarray(rows), ["path", "start_s"]]
            self.groups = [(p, g.index.to_numpy(), g["start_s"].to_numpy()) for p, g in sub.groupby("path", sort=False)]

        def __len__(self):
            return len(self.groups)

        def __getitem__(self, i):
            path, rr, ss = self.groups[i]
            try:
                end = int(ss.max()) + WIN
                if end <= 120:
                    x = read_audio(path, 0, end)
                    w = np.stack([x[int(s) * SR: int(s) * SR + N] for s in ss])
                else:
                    w = np.stack([read_audio(path, float(s), WIN) for s in ss])
            except Exception as e:
                print(f"read error {path}: {e}")
                w = np.zeros((len(ss), N), np.float32)
            return rr, w


    class WindowItems(Dataset):
        def __init__(self, rows):
            self.rows = np.asarray(rows)

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            try:
                w = read_audio(W.at[r, "path"], float(W.at[r, "start_s"]), WIN)
            except Exception as e:
                print(f"read error {W.at[r, 'path']}: {e}")
                w = np.zeros(N, np.float32)
            return torch.from_numpy(w), int(r)


    def batches_by_file(rows, bs):
        loader = DataLoader(FileWindows(rows), batch_size=None, shuffle=False, num_workers=CFG.workers,
                            prefetch_factor=4 if CFG.workers else None)
        bx, br = [], []
        for rr, w in loader:
            bx.append(np.asarray(w, np.float32)); br.append(np.asarray(rr))
            if sum(len(b) for b in br) >= bs:
                yield np.concatenate(br), torch.from_numpy(np.concatenate(bx))
                bx, br = [], []
        if br:
            yield np.concatenate(br), torch.from_numpy(np.concatenate(bx))


    def amp_ctx():
        return torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda")


    FP32_REDO = {"windows": 0}


    @torch.no_grad()
    def features(wave):
        """Backbone features in fp16 for speed; windows whose fp16 result overflows (inf/NaN) are recomputed in fp32."""
        wave = torch.nan_to_num(wave.to(DEVICE, non_blocking=True))
        with amp_ctx():
            f = FEAT(wave).float()
        bad = ~torch.isfinite(f).flatten(1).all(1)
        if bad.any():
            f[bad] = FEAT(wave[bad]).float()          # outside autocast = full precision
            FP32_REDO["windows"] += int(bad.sum())
        return f


    @torch.no_grad()
    def apn_scores(feat):
        """AudioProtoPNet's own head on a feature batch -> probabilities for our birds (unknown birds = 0).
        It scores ~48,700 prototypes, so it runs on chunks of 8 windows to fit in GPU memory."""
        out = [torch.sigmoid(APN_HEAD(feat[i:i + 8])[0].float())[:, APN_COLS].cpu() for i in range(0, len(feat), 8)]
        return (torch.cat(out).numpy() * APN_MAPPED[None]).astype(np.float32)


    def make_optimizer(head, steps):
        groups = [{"params": [head.w, head.b, head.w_bg, head.b_bg], "lr": CFG.lr_heads},
                  {"params": [head.protos], "lr": CFG.lr_prototypes}]
        if head.adapter is not None:
            groups.append({"params": list(head.adapter.parameters()), "lr": CFG.lr_heads})
        opt = torch.optim.AdamW(groups, weight_decay=CFG.weight_decay)
        warm = max(1, int(CFG.warmup_frac * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(steps, 1)))))
        return opt, sched


    def head_loss(head, logits, y, m):
        return asl_masked(logits, y, m) + CFG.ortho_lambda * head.ortho_loss()


    def build_head(v):
        """A fresh head for variant v, with its prototype initialisation."""
        s = VARIANTS[v]
        init, frozen = make_init(s["J"], s["n_bg"])
        return ProtoHead(D, init, s["J"], s["n_bg"], CFG.adapter_dim if s["adapter"] else 0,
                         frozen if s["freeze_apn"] else None).to(DEVICE)


    if run_stage("4_model"):
        with Stage("4_model"):
            seed_all(CFG.seed)
            apn, id2label = load_apn()
            apn = apn.to(DEVICE).eval()
            for p_ in apn.parameters():
                p_.requires_grad_(False)
            lab2id = {v.lower(): k for k, v in id2label.items()}
            APN_IDX = np.array([lab2id.get(c.lower(), -1) for c in BIRD_CODES])   # our bird -> APN class
            APN_MAPPED = APN_IDX >= 0
            APN_COLS = torch.from_numpy(np.where(APN_MAPPED, APN_IDX, 0)).to(DEVICE)
            APN_HEAD = apn.head
            feat_net = FeatureNet(apn.model.backbone).to(DEVICE).eval()
            FEAT = nn.DataParallel(feat_net) if N_GPU > 1 else feat_net
            D = int(features(torch.zeros(1, N)).shape[1])
            print(f"AudioProtoPNet knows {APN_MAPPED.sum()} of our {NB} bird classes (eBird code match); "
                  f"feature depth {D}; backbone on {max(N_GPU, 1)} device(s)")
            unknown = [f"{BIRD_CODES[k]} ({NAME[BIRD[k]]})" for k in np.flatnonzero(~APN_MAPPED)]
            print(f"birds AudioProtoPNet does not know ({len(unknown)}):", ", ".join(unknown) or "none")
            RUN["apn_known_birds"] = int(APN_MAPPED.sum())
            RUN["apn_unknown_birds"] = unknown

            # ---- prototype initialisation material ----
            PV = apn.head.prototype_vectors.detach().float().cpu()[:, :D, 0, 0]      # [9736*5, D], class = index // 5
            J_MAX = max(s["J"] for s in VARIANTS.values())
            BG_MAX = max(s["n_bg"] for s in VARIANTS.values())
            rng = np.random.default_rng(CFG.seed)
            tr = ROWS["train"]
            # data patches: for each bird, up to J_MAX training windows; for background, bird-free soundscape windows
            pick = {k: rng.permutation(tr[Y[tr, k] == 1])[:J_MAX] for k in range(NB)}
            bg_rows = ROWS["pool"]
            pick[-1] = rng.permutation(bg_rows)[:BG_MAX] if len(bg_rows) else np.array([], int)
            need = np.unique(np.concatenate([v for v in pick.values() if len(v)] or [np.array([], int)]))
            DIST, TYP = {}, {}
            for rr, x in batches_by_file(need, CFG.batch_size):
                f = F.normalize(features(x).flatten(2), dim=1)                        # [B, D, HW]
                simm = (f * f.mean(2, keepdim=True)).sum(1)                           # similarity to the window mean
                dist2 = simm.topk(min(2, simm.shape[1]), dim=1, largest=False).indices   # 2 most distinctive positions
                typ = simm.argmax(1)                                                  # most typical position
                for i, r in enumerate(rr):
                    DIST[r] = [f[i, :, j].cpu() for j in dist2[i]]
                    TYP[r] = f[i, :, typ[i]].cpu()
            DATA_VECS = {}
            for k, rs in pick.items():
                if k == -1:
                    DATA_VECS[k] = [TYP[r] for r in rs]
                else:   # first the most distinctive patch of each window, then the second most distinctive ones
                    DATA_VECS[k] = [DIST[r][0] for r in rs] + [DIST[r][1] for r in rs if len(DIST[r]) > 1]
            print(f"prototype material: {len(need)} windows encoded for data-initialised prototypes")

            def make_init(J, n_bg):
                """[NB*J + n_bg, D] initial prototypes and the mask of rows copied from AudioProtoPNet."""
                g = torch.Generator().manual_seed(CFG.seed)
                init = torch.randn(NB * J + n_bg, D, generator=g) * 0.01
                from_apn = torch.zeros(NB * J + n_bg, dtype=torch.bool)
                for k in range(NB):
                    slots = list(range(k * J, (k + 1) * J))
                    if APN_MAPPED[k]:
                        n_apn = min(J, 5)
                        init[slots[:n_apn]] = PV[APN_IDX[k] * 5: APN_IDX[k] * 5 + n_apn]
                        from_apn[slots[:n_apn]] = True
                        slots = slots[n_apn:]
                    for s_, v in zip(slots, DATA_VECS.get(k, [])):
                        init[s_] = v + 0.01 * torch.randn(D, generator=g)
                for s_, v in zip(range(NB * J, NB * J + n_bg), DATA_VECS.get(-1, [])):
                    init[s_] = v + 0.01 * torch.randn(D, generator=g)
                return init, from_apn

            for v, s in VARIANTS.items():
                init, fr = make_init(s["J"], s["n_bg"])
                print(f"  {s['name']:<42} {len(init):>6} prototypes ({int(fr.sum())} from AudioProtoPNet"
                      f"{', frozen' if s['freeze_apn'] else ''}){' + adapter' if s['adapter'] else ''}"
                      f"{' + noise augmentation' if s['aug'] else ''}")

# ## Stage 5 · Feature caches and the noise bank
# 
# The backbone is frozen, so a window's feature map never changes. We compute it **once** and store it for:
# - **all windows of the labeled soundscape files**, used for fine-tuning and prediction in every fold;
# - a **replay set** of focal training windows, mixed into the soundscape fine-tuning so that focal knowledge is kept.
# 
# AudioProtoPNet's own scores for the soundscape windows are stored too; that is the "as published" reference.
# 
# **The noise bank for augmentation** comes from windows of unlabeled soundscapes (from sessions with no labels). They are scored with AudioProtoPNet, and the windows with the **lowest** bird score are kept as "bird-free" background noise.
def stage_15():
    global LSS_APN, LSS_FEAT, LSS_ROWS, NOISE, NOISE_T, REPLAY_FEAT, REPLAY_ROWS, _, cache_features, keep, kpos, nb_path, pmax, ppos, prow, rng, rr, x
    # ── Stage 5 · Feature caches and the noise bank ────────────────────────────────

    def cache_features(name, rows, with_apn=False):
        """Feature maps (fp16, CPU) for rows, in row order; saved to disk so a restart does not redo them."""
        path = OUT / "cache" / f"{name}.pt"
        if path.exists():
            d = torch.load(path, weights_only=False)
            if np.array_equal(d["rows"], rows):
                print(f"{name}: loaded {len(rows)} cached feature maps")
                return d["feat"], d.get("apn")
        rows = np.asarray(rows)
        pos = {r: i for i, r in enumerate(rows)}
        feat, apn = None, (np.zeros((len(rows), NB), np.float32) if with_apn else None)
        for rr, x in batches_by_file(rows, CFG.batch_size * 2):
            f = features(x)
            if feat is None:
                feat = torch.zeros((len(rows), *f.shape[1:]), dtype=torch.float16)
            idx = torch.as_tensor([pos[r] for r in rr])
            feat[idx] = f.half().cpu()
            if with_apn:
                apn[idx.numpy()] = apn_scores(f)
        torch.save({"rows": rows, "feat": feat, "apn": apn}, path)
        print(f"{name}: {len(rows)} feature maps {tuple(feat.shape[1:])}, {feat.numel() * 2 / 1e9:.2f} GB")
        return feat, apn


    if run_stage("5_caches"):
        with Stage("5_caches"):
            LSS_ROWS = ROWS["lss_files"]
            LSS_FEAT, LSS_APN = cache_features("lss_files", LSS_ROWS, with_apn=True)
            rng = np.random.default_rng(CFG.seed + 7)
            REPLAY_ROWS = np.sort(rng.permutation(ROWS["train"])[: CFG.focal_replay_windows])
            REPLAY_FEAT, _ = cache_features("focal_replay", REPLAY_ROWS)

            # noise bank: the most bird-free unlabeled soundscape windows
            NOISE = None
            if any(s["aug"] for s in VARIANTS.values()):
                nb_path = OUT / "cache" / "noise_bank.npy"
                if nb_path.exists():
                    NOISE = np.load(nb_path)
                else:
                    prow = ROWS["pool"]
                    ppos = {r: i for i, r in enumerate(prow)}
                    pmax = np.zeros(len(prow), np.float32)
                    for rr, x in batches_by_file(prow, CFG.batch_size * 2):
                        pmax[[ppos[r] for r in rr]] = apn_scores(features(x)).max(1)
                    keep = prow[np.argsort(pmax, kind="stable")[: CFG.noise_bank_size]]
                    NOISE = np.zeros((len(keep), N), np.float16)
                    kpos = {r: i for i, r in enumerate(keep)}
                    for rr, x in batches_by_file(keep, CFG.batch_size * 2):
                        NOISE[[kpos[r] for r in rr]] = x.numpy().astype(np.float16)
                    np.save(nb_path, NOISE)
                    print(f"noise bank: {len(keep)} windows kept of {len(prow)} screened; AudioProtoPNet max bird score "
                          f"kept <= {np.sort(pmax)[len(keep) - 1]:.3f} (median of all screened {np.median(pmax):.3f})")
                NOISE_T = torch.from_numpy(NOISE).to(DEVICE)
                print(f"noise bank on GPU: {tuple(NOISE_T.shape)}")

# ## Stage 6 · Base training: all variants in one pass over the focal training clips
# 
# For every batch, the frozen backbone runs **once on the clean audio**, and its features train all variants without augmentation. If any variant uses augmentation (V5, V6), the backbone also runs **once on an augmented copy** of the batch.
# 
# **The augmentation, per clip and with probability 0.8:**
# 1. With probability 0.5, low-pass filter the clip at 3–10 kHz, because distant birds lose their high notes.
# 2. Pick a random bird-free soundscape window from the noise bank and keep its natural loudness.
# 3. Scale the bird clip so the bird-to-noise ratio is between −3 and +12 dB, then add the two.
# 
# The labels don't change. A checkpoint is saved after every epoch, so an interrupted run resumes from there.
def stage_17():
    global BASE, augment, train_base
    # ── Stage 6 · Base training (all variants at once) ─────────────────────────────

    @torch.no_grad()
    def augment(wave):
        """[ours] Make focal clips sound like distant birds in a real soundscape (see the text above)."""
        wave = wave.to(DEVICE).float()
        B = len(wave)
        out = wave.clone()
        use = torch.rand(B, device=DEVICE) < CFG.aug_prob
        if not use.any():
            return out
        x = wave[use]
        lp = torch.rand(len(x), device=DEVICE) < CFG.aug_lowpass_prob
        if lp.any():
            X = torch.fft.rfft(x[lp], dim=1)
            freqs = torch.fft.rfftfreq(x.shape[1], 1 / SR).to(DEVICE)
            cut = torch.empty(int(lp.sum()), 1, device=DEVICE).uniform_(*CFG.aug_lowpass_hz)
            x[lp] = torch.fft.irfft(X * (freqs[None] <= cut), n=x.shape[1], dim=1)
        noise = NOISE_T[torch.randint(0, len(NOISE_T), (len(x),), device=DEVICE)].float()
        p_n = noise.pow(2).mean(1, keepdim=True)
        p_b = x.pow(2).mean(1, keepdim=True).clamp_min(1e-10)
        snr = torch.empty(len(x), 1, device=DEVICE).uniform_(*CFG.aug_snr_db)
        scale = torch.where(p_n > 1e-10, torch.sqrt(p_n * 10 ** (snr / 10) / p_b), torch.ones_like(p_b))
        out[use] = x * scale + noise
        return out


    def train_base():
        """Trains the base head of every variant on focal training windows; checkpoint every epoch."""
        done = {v: OUT / "models" / f"base_{v}.pt" for v in VARIANTS}
        heads = {v: build_head(v) for v in VARIANTS}
        if all(p.exists() for p in done.values()):
            for v, h in heads.items():
                h.load_state_dict(torch.load(done[v], map_location=DEVICE, weights_only=True))
            print("base heads already trained, loaded")
            return heads
        rows = ROWS["train"]
        loader = DataLoader(WindowItems(rows), CFG.batch_size, shuffle=True, drop_last=True,
                            num_workers=CFG.workers, persistent_workers=CFG.workers > 0,
                            prefetch_factor=4 if CFG.workers else None)
        steps = CFG.base_epochs * len(loader)
        opts = {v: make_optimizer(h, steps) for v, h in heads.items()}
        state_path = OUT / "models" / "base_state.pt"
        start = 1
        if state_path.exists():
            st = torch.load(state_path, map_location=DEVICE, weights_only=False)
            for v in heads:
                heads[v].load_state_dict(st["heads"][v])
                opts[v][0].load_state_dict(st["opt"][v]); opts[v][1].load_state_dict(st["sched"][v])
            start = st["epoch"] + 1
            print(f"resuming base training at epoch {start}")
        Yt, Mt = torch.from_numpy(Y).to(DEVICE), torch.from_numpy(M).to(DEVICE)
        any_clean = any(not s["aug"] for s in VARIANTS.values())
        any_aug = any(s["aug"] for s in VARIANTS.values())
        print(f"base training: {len(rows):,} focal windows/epoch, {CFG.base_epochs} epochs, {len(heads)} heads, "
              f"{'2 backbone passes (clean + augmented)' if any_clean and any_aug else '1 backbone pass'} per batch")
        for ep in range(start, CFG.base_epochs + 1):
            t0 = time.time()
            tot, n, skipped = defaultdict(float), 0, defaultdict(int)
            for h in heads.values():
                h.train()
            for wave, r in loader:
                r = r.to(DEVICE)
                y, m = Yt[r], Mt[r]
                feats = {}
                if any_clean:
                    feats[False] = features(wave)
                if any_aug:
                    feats[True] = features(augment(wave))
                for v, h in heads.items():
                    loss = head_loss(h, h(feats[VARIANTS[v]["aug"]]), y, m)
                    if not torch.isfinite(loss):          # never let one bad batch poison the weights
                        skipped[v] += 1
                        continue
                    opt, sched = opts[v]
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step(); sched.step()
                    tot[v] += loss.item()
                n += 1
            msg = "  ".join(f"{v} {tot[v] / max(n, 1):.3f}" for v in heads)
            print(f"  epoch {ep}/{CFG.base_epochs} ({(time.time() - t0) / 60:.1f} min)  loss: {msg}"
                  + (f"  skipped batches: {dict(skipped)}" if skipped else ""))
            torch.save({"heads": {v: h.state_dict() for v, h in heads.items()},
                        "opt": {v: o[0].state_dict() for v, o in opts.items()},
                        "sched": {v: o[1].state_dict() for v, o in opts.items()}, "epoch": ep}, state_path)
        for v, h in heads.items():
            torch.save(h.state_dict(), done[v])
        state_path.unlink(missing_ok=True)
        return heads


    if run_stage("6_base"):
        with Stage("6_base"):
            seed_all(CFG.seed)
            BASE = train_base()
            print("windows recomputed in fp32 after an fp16 overflow so far:", FP32_REDO["windows"])

# ## Stage 7 · Cross-validation: fine-tune on soundscapes, predict the held-out fold
# 
# For each fold k and each variant:
# 1. Start from the variant's base head.
# 2. Fine-tune it on the labeled soundscape windows of the **other** folds (repeated 4× per epoch), plus the focal replay set, using cached features.
# 3. Predict **every window** of fold k's files.
# 
# This gives out-of-fold predictions for all labeled soundscape windows. Each window is predicted by a model that never saw its recording session. The base heads' predictions (before soundscape fine-tuning) are kept too, to show what the fine-tuning adds.
def stage_19():
    global OOF, OOF_BASE, finetune_fold, fold_of, head, k, predict_cached, t0, te, v
    # ── Stage 7 · Cross-validation over soundscape sessions ────────────────────────

    @torch.no_grad()
    def predict_cached(head, feat, bs=256):
        head.eval()
        out = [torch.sigmoid(head(feat[i:i + bs].to(DEVICE).float())).cpu() for i in range(0, len(feat), bs)]
        return torch.cat(out).numpy()[:, :NB]


    def finetune_fold(v, k):
        """Variant v's base head fine-tuned on soundscape folds != k (+ focal replay), from cached features."""
        path = OUT / "models" / f"fold{k}_{v}.pt"
        head = build_head(v)
        if path.exists():
            head.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
            return head
        head.load_state_dict(BASE[v].state_dict())
        lss_pos = np.flatnonzero((KIND[LSS_ROWS] == "lss") & (FOLD[LSS_ROWS] != k))   # positions in LSS_FEAT
        items = [("l", i) for i in np.tile(lss_pos, CFG.ft_lss_repeat)] + [("r", i) for i in range(len(REPLAY_ROWS))]
        nb = max(1, len(items) // CFG.batch_size)
        opt, sched = make_optimizer(head, CFG.ft_epochs * nb)
        rng = np.random.default_rng(CFG.seed + 100 * k + int(v[1:]))
        for ep in range(CFG.ft_epochs):
            head.train()
            order = rng.permutation(len(items))
            for b in range(nb):
                sel = [items[i] for i in order[b * CFG.batch_size:(b + 1) * CFG.batch_size]]
                li = [i for s, i in sel if s == "l"]
                ri = [i for s, i in sel if s == "r"]
                feat = torch.cat([LSS_FEAT[li], REPLAY_FEAT[ri]]).to(DEVICE).float()
                rows = np.concatenate([LSS_ROWS[li], REPLAY_ROWS[ri]]).astype(int)
                y, m = torch.from_numpy(Y[rows]).to(DEVICE), torch.from_numpy(M[rows]).to(DEVICE)
                loss = head_loss(head, head(feat), y, m)
                if not torch.isfinite(loss):
                    continue
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step(); sched.step()
        torch.save(head.state_dict(), path)
        return head


    if run_stage("7_folds"):
        with Stage("7_folds"):
            seed_all(CFG.seed)
            fold_of = FOLD[LSS_ROWS]
            OOF = {v: np.zeros((len(LSS_ROWS), NB), np.float32) for v in VARIANTS}       # after soundscape fine-tune
            OOF_BASE = {v: predict_cached(BASE[v], LSS_FEAT) for v in VARIANTS}          # base head only
            for k in range(CFG.n_folds):
                t0 = time.time()
                te = np.flatnonzero(fold_of == k)
                for v in VARIANTS:
                    head = finetune_fold(v, k)
                    OOF[v][te] = predict_cached(head, LSS_FEAT[te])
                print(f"  fold {k}: {len(te)} windows predicted by {len(VARIANTS)} variants "
                      f"({(time.time() - t0) / 60:.1f} min)")
            np.savez(OUT / "reports" / "oof_predictions.npz", rows=LSS_ROWS, apn=LSS_APN,
                     **{f"ft_{v}": a for v, a in OOF.items()}, **{f"base_{v}": a for v, a in OOF_BASE.items()})

# ## Stage 8 · Focal test clips
# 
# The held-out focal test windows are read from disk, and the backbone runs once per batch. Each variant's score is the **average of its 5 fold models**. AudioProtoPNet as published is scored on the same features. The clip score is the maximum over the clip's windows.
def stage_21():
    global FOCAL_SCORES, FT_ROWS, clip_level, d, f, fold_heads, fpath, hs, idx, pos, rr, v, x
    # ── Stage 8 · Focal test clips ──────────────────────────────────────────────────

    def clip_level(scores, rows):
        """Window scores -> (clip labels, clip scores = max over the clip's windows)."""
        f = FIDX[rows]
        order = np.argsort(f, kind="stable")
        files, start = np.unique(f[order], return_index=True)
        y = np.zeros((len(files), NB), np.int8)
        y[np.arange(len(files)), F_PRIMARY[files]] = 1
        for j, fi in enumerate(files):
            y[j, F_SECOND[fi]] = 1
        return y, np.maximum.reduceat(np.asarray(scores, np.float32)[order], start, axis=0)


    if run_stage("8_focal"):
        with Stage("8_focal"):
            fpath = OUT / "reports" / "focal_test_scores.npz"
            FT_ROWS = ROWS["focal_test"]
            if fpath.exists():
                d = np.load(fpath)
                FOCAL_SCORES = {k: d[k] for k in d.files if k != "rows"}
                print("focal test scores loaded")
            else:
                fold_heads = {v: [finetune_fold(v, k).eval() for k in range(CFG.n_folds)] for v in VARIANTS}
                pos = {r: i for i, r in enumerate(FT_ROWS)}
                FOCAL_SCORES = {k: np.zeros((len(FT_ROWS), NB), np.float32) for k in ["apn", *VARIANTS]}
                with torch.no_grad():
                    for rr, x in batches_by_file(FT_ROWS, CFG.batch_size * 2):
                        f = features(x)
                        idx = [pos[r] for r in rr]
                        FOCAL_SCORES["apn"][idx] = apn_scores(f)
                        for v, hs in fold_heads.items():
                            FOCAL_SCORES[v][idx] = torch.stack([torch.sigmoid(h(f)) for h in hs]).mean(0)[:, :NB].cpu().numpy()
                np.savez(fpath, rows=FT_ROWS, **FOCAL_SCORES)
                del fold_heads
            print(f"{len(FT_ROWS)} focal test windows from {len(np.unique(FIDX[FT_ROWS]))} clips scored")

# ## Stage 9 · Results and graphs
# 
# - **Soundscapes:** macro ROC-AUC over bird species, computed on the out-of-fold predictions of **all** labeled soundscape windows (5-fold cross-validation).
# - **Focal clips:** macro ROC-AUC on the held-out focal test clips.
# - **95% intervals:** bootstrap over whole recordings (soundscape files or focal clips), 1,000 resamples.
# - **Paired comparisons:** every variant against V0, on the same resamples. **If the interval of a difference excludes 0, the difference is real.**
# - **AudioProtoPNet as published** can only be scored on the birds it knows, so every comparison against it uses those birds only.
# 
# **Graphs:**
# 1. All models, soundscapes and focal clips. This has the same layout as v1's graph.
# 2. The effect of post-processing on soundscapes: raw, smoothed, and smoothed + file boost.
def stage_23():
    global APN_NAME, BOOT, FT, PAIRED, PER, PP, PP_BOOT, RES, S_ALL, _, allv, ax, axes, bc, boots_c, boots_s, bs, bs_b, bs_c, bs_s, c, ci, ci_diff, col, cols, comp, comp_pp, d, evaluate, fast_auc_per_class, fidx, fig, files_s, ft_rows, h, h_, hi, i, j, key, lab, lab_, left, lo, m, mask_of, mode, modes, names, nm, order, paired, palette, per, per_b, per_c, per_s, plt, postprocess, pp_rows, rankdata, right, rng, rng_c, s, sc, scape_scores, sp, tab, title, uf, v, v0, v_, val, vals, y_, y_c, y_s, yy
    # ── Stage 9 · Results and graphs ────────────────────────────────────────────────
    import matplotlib.pyplot as plt
    from scipy.stats import rankdata


    def fast_auc_per_class(y, s):
        y = y.astype(np.float64)
        pos = y.sum(0)
        neg = len(y) - pos
        ranks = rankdata(s, axis=0)
        auc = ((ranks * y).sum(0) - pos * (pos + 1) / 2) / np.maximum(pos * neg, 1)
        return np.where((pos > 0) & (neg > 0), auc, np.nan)


    def postprocess(S, rows, smooth=True, boost=True):
        """[ours, fixed in advance] smoothing over neighbouring windows of the same file, then a file-level boost."""
        S = np.asarray(S, np.float32).copy()
        df = pd.DataFrame({"f": W.loc[rows, "filename"].to_numpy(), "t": W.loc[rows, "start_s"].to_numpy(),
                           "i": np.arange(len(rows))})
        wp, wc, wn = CFG.smooth_weights
        for _, g in df.groupby("f"):
            idx = g.sort_values("t")["i"].to_numpy()
            x = S[idx]
            if smooth and len(idx) > 1:
                prev = np.vstack([x[:1] * 0, x[:-1]]); nxt = np.vstack([x[1:], x[:1] * 0])
                wsum = np.full((len(idx), 1), wc, np.float32)
                wsum[1:] += wp; wsum[:-1] += wn
                x = (wc * x + wp * prev + wn * nxt) / wsum
            if boost:
                x = (1 - CFG.file_boost) * x + CFG.file_boost * x.max(0, keepdims=True)
            S[idx] = x
        return S


    def ci(a):
        return f"[{np.nanpercentile(a, 2.5):.3f}, {np.nanpercentile(a, 97.5):.3f}]"


    def ci_diff(a):
        return f"[{np.nanpercentile(a, 2.5):+.4f}, {np.nanpercentile(a, 97.5):+.4f}]"


    if run_stage("9_eval"):
        with Stage("9_eval"):
            # ---------------- data for scoring ----------------
            lab = np.flatnonzero(KIND[LSS_ROWS] == "lss")                 # labeled windows among LSS_ROWS
            y_s = Y[LSS_ROWS[lab], :NB]
            files_s = W.loc[LSS_ROWS[lab], "filename"].to_numpy()
            uf = np.unique(files_s)
            fidx = {f: np.flatnonzero(files_s == f) for f in uf}
            rng = np.random.default_rng(CFG.seed)
            boots_s = [np.concatenate([fidx[f] for f in rng.choice(uf, len(uf))]) for _ in range(CFG.n_boot)]
            y_c, _ = clip_level(FOCAL_SCORES["apn"], FT_ROWS)
            rng_c = np.random.default_rng(CFG.seed + 1)
            boots_c = [rng_c.integers(0, len(y_c), len(y_c)) for _ in range(CFG.n_boot)]

            APN_NAME = "AudioProtoPNet as published"
            names = {APN_NAME: "apn", **{s["name"]: v for v, s in VARIANTS.items()}}
            mask_of = lambda key: APN_MAPPED if key == "apn" else np.ones(NB, bool)
            S_ALL = {"apn": LSS_APN, **OOF}                              # all windows of labeled files

            def scape_scores(key, mode="raw"):
                S = S_ALL[key] if key in S_ALL else OOF_BASE[key[5:]]
                if mode == "smooth":
                    S = postprocess(S, LSS_ROWS, boost=False)
                elif mode == "smooth+boost":
                    S = postprocess(S, LSS_ROWS)
                return S[lab]

            def evaluate(S, mask, y, boots):
                per = np.where(mask, fast_auc_per_class(y, S), np.nan)
                bs = np.array([np.nanmean(np.where(mask, fast_auc_per_class(y[b], S[b]), np.nan)) for b in boots])
                return per, bs

            # ---------------- main table ----------------
            tab, BOOT, PER = {}, {}, {}
            for nm, key in names.items():
                m = mask_of(key)
                per_s, bs_s = evaluate(scape_scores(key), m, y_s, boots_s)
                _, sc = clip_level(FOCAL_SCORES[key], FT_ROWS)
                per_c, bs_c = evaluate(sc, m & FOCAL_EVAL, y_c, boots_c)
                BOOT[nm], PER[nm] = (bs_s, bs_c), (per_s, per_c)
                tab[nm] = {"soundscape AUC (CV)": np.nanmean(per_s), "species (soundscape)": int(np.isfinite(per_s).sum()),
                           "soundscape 95%": ci(bs_s), "focal clip AUC": np.nanmean(per_c),
                           "species (focal)": int(np.isfinite(per_c).sum()), "focal 95%": ci(bs_c)}
            RES = pd.DataFrame(tab).T
            print("RESULTS, bird classes (macro ROC-AUC). Soundscapes: 5-fold CV over sessions. Focal: held-out clips.")
            show(RES.round(4))
            RES.to_csv(OUT / "reports" / "results.csv")

            # ---------------- paired comparisons ----------------
            comp = []
            v0 = VARIANTS["V0"]["name"] if "V0" in VARIANTS else None

            def paired(a_name, b_name, a_s, b_s, a_c=None, b_c=None, note=""):
                d = a_s - b_s
                row = {"comparison": f"{a_name}  minus  {b_name}{note}", "soundscape diff": round(float(np.nanmean(d)), 4),
                       "soundscape 95%": ci_diff(d), "share > 0": f"{np.nanmean(d > 0):.0%}",
                       "real?": "yes" if (np.nanpercentile(d, 2.5) > 0 or np.nanpercentile(d, 97.5) < 0) else "no"}
                if a_c is not None:
                    dc = a_c - b_c
                    row.update({"focal diff": round(float(np.nanmean(dc)), 4), "focal 95%": ci_diff(dc)})
                else:
                    row.update({"focal diff": "n/a", "focal 95%": "n/a"})
                comp.append(row)

            if v0:
                for v, s in VARIANTS.items():
                    if v != "V0":
                        paired(s["name"], v0, BOOT[s["name"]][0], BOOT[v0][0], BOOT[s["name"]][1], BOOT[v0][1])
            # against AudioProtoPNet, on the birds it knows
            for v in [x for x in ("V0",) if x in VARIANTS] + [max(VARIANTS, key=lambda x: RES.loc[VARIANTS[x]["name"],
                                                                                              "soundscape AUC (CV)"])]:
                nm = VARIANTS[v]["name"]
                _, bs = evaluate(scape_scores(v), APN_MAPPED, y_s, boots_s)
                _, sc = clip_level(FOCAL_SCORES[v], FT_ROWS)
                _, bc = evaluate(sc, APN_MAPPED & FOCAL_EVAL, y_c, boots_c)
                paired(nm, APN_NAME, bs, BOOT[APN_NAME][0], bc, BOOT[APN_NAME][1], "  (APN's birds)")
            PAIRED = pd.DataFrame(comp).drop_duplicates("comparison")
            print("\nPAIRED COMPARISONS (same resamples; 'real?' = interval excludes 0):")
            show(PAIRED)
            PAIRED.to_csv(OUT / "reports" / "paired.csv", index=False)

            # ---------------- post-processing and soundscape fine-tuning ----------------
            pp_rows, PP_BOOT = [], {}
            for nm, key in names.items():
                m = mask_of(key)
                for mode in ("raw", "smooth", "smooth+boost"):
                    per, bs = evaluate(scape_scores(key, mode), m, y_s, boots_s)
                    PP_BOOT[(nm, mode)] = bs
                    pp_rows.append({"model": nm, "post-processing": mode, "soundscape AUC (CV)": np.nanmean(per),
                                    "95%": ci(bs)})
            PP = pd.DataFrame(pp_rows)
            print("\nPOST-PROCESSING (soundscapes; settings fixed in advance):")
            show(PP.pivot(index="model", columns="post-processing", values="soundscape AUC (CV)")
                 [["raw", "smooth", "smooth+boost"]].round(4))
            for nm in names:
                d = PP_BOOT[(nm, "smooth+boost")] - PP_BOOT[(nm, "raw")]
                comp_pp = f"{nm}: smooth+boost minus raw = {np.nanmean(d):+.4f} {ci_diff(d)}"
                print("  " + comp_pp)
            PP.to_csv(OUT / "reports" / "postprocessing.csv", index=False)

            ft_rows = []
            for v, s in VARIANTS.items():
                per_b, bs_b = evaluate(scape_scores("base_" + v), np.ones(NB, bool), y_s, boots_s)
                d = BOOT[s["name"]][0] - bs_b
                ft_rows.append({"variant": s["name"], "base only": round(float(np.nanmean(per_b)), 4),
                                "after soundscape fine-tune": round(float(RES.loc[s["name"], "soundscape AUC (CV)"]), 4),
                                "gain": round(float(np.nanmean(d)), 4), "gain 95%": ci_diff(d)})
            FT = pd.DataFrame(ft_rows)
            print("\nWHAT THE SOUNDSCAPE FINE-TUNING ADDS:")
            show(FT)
            FT.to_csv(OUT / "reports" / "finetune_effect.csv", index=False)

            # ---------------- per species (soundscapes) ----------------
            sp = pd.DataFrame({"code": BIRD_CODES, "name": [NAME[i] for i in BIRD],
                               "windows with bird": y_s.sum(0).astype(int),
                               "known to APN": APN_MAPPED})
            for nm in names:
                sp[nm] = PER[nm][0]
            sp = sp[np.isfinite(sp[[c for c in names if c != APN_NAME]].to_numpy(float)).any(1)]
            sp = sp.sort_values(v0 if v0 else list(names)[1])
            print("\nPER SPECIES, soundscapes (sorted by V0, worst first):")
            show(sp.round(3), 60)
            sp.to_csv(OUT / "reports" / "per_species_soundscape.csv", index=False)

            # ---------------- graph 1: the main result (same layout as v1) ----------------
            order = list(names)
            palette = ["#8A8F98", "#B9B4A8", "#2E6FD8", "#7B61D9", "#E8873A", "#3A9D5D", "#D64545", "#1B9AAA",
                       "#C2185B", "#6D4C41"]
            cols = [palette[i % len(palette)] for i in range(len(order))]
            fig, axes = plt.subplots(1, 2, figsize=(13, 0.62 * len(order) + 1.6), sharey=True)
            for ax, col, j, title in ((axes[0], "soundscape AUC (CV)", 0,
                                       f"Soundscapes, 5-fold CV ({int(RES['species (soundscape)'].max())} species)"),
                                      (axes[1], "focal clip AUC", 1,
                                       f"Test focal clips (~{int(RES['species (focal)'].max())} species)")):
                vals = RES.loc[order, col].astype(float).to_numpy()
                lo = np.array([np.nanpercentile(BOOT[n][j], 2.5) for n in order])
                hi = np.array([np.nanpercentile(BOOT[n][j], 97.5) for n in order])
                left = max(0.0, np.floor((np.nanmin(lo) - (0.03 if j == 0 else 0.005)) * 100) / 100)
                right = 1.0 if j == 0 else min(1.0, np.ceil((np.nanmax(hi) + 0.005) * 100) / 100)
                yy = np.arange(len(order))[::-1]
                ax.barh(yy, vals - left, left=left, color=cols)
                ax.errorbar(vals, yy, xerr=[np.clip(vals - lo, 0, None), np.clip(hi - vals, 0, None)], fmt="none",
                            color="black", capsize=4, lw=1.4)
                for y_, val in zip(yy, vals):
                    ax.text(left + (right - left) * 0.02, y_, f"{val:.3f}", va="center", color="white", fontsize=10,
                            fontweight="bold")
                ax.set_xlim(left, right); ax.set_title(title, fontsize=12)
                ax.set_xlabel("macro ROC-AUC (black bars: 95% interval)")
            axes[0].set_yticks(np.arange(len(order))[::-1])
            axes[0].set_yticklabels([n.replace(" (", "\n(") if len(n) > 26 else n for n in order], fontsize=9)
            plt.tight_layout(); plt.savefig(OUT / "reports" / "graph1_results.png", dpi=150); plt.close()

            # ---------------- graph 2: post-processing on soundscapes ----------------
            modes = [("raw", "#B9B4A8", "raw"), ("smooth", "#2E6FD8", "smoothed"),
                     ("smooth+boost", "#3A9D5D", "smoothed + file boost")]
            fig, ax = plt.subplots(figsize=(11, 0.75 * len(order) + 1.4))
            h = 0.26
            allv = []
            for i, (mode, c, lab_) in enumerate(modes):
                v_ = PP.set_index(["model", "post-processing"]).loc[[(n, mode) for n in order], "soundscape AUC (CV)"]
                v_ = v_.astype(float).to_numpy(); allv += list(v_)
                lo = np.array([np.nanpercentile(PP_BOOT[(n, mode)], 2.5) for n in order])
                hi = np.array([np.nanpercentile(PP_BOOT[(n, mode)], 97.5) for n in order])
                yy = np.arange(len(order))[::-1] + (1 - i) * h
                ax.barh(yy, v_, height=h, color=c, label=lab_)
                ax.errorbar(v_, yy, xerr=[np.clip(v_ - lo, 0, None), np.clip(hi - v_, 0, None)], fmt="none",
                            color="black", capsize=2, lw=0.9)
                for y_, val, h_ in zip(yy, v_, hi):
                    ax.text(max(val, h_) + 0.003, y_, f"{val:.3f}", va="center", fontsize=7.5)
            ax.set_yticks(np.arange(len(order))[::-1]); ax.set_yticklabels(order, fontsize=9)
            ax.set_xlim(max(0.0, np.floor((np.nanmin(allv) - 0.06) * 100) / 100), 1.0)
            ax.set_xlabel("soundscape macro ROC-AUC, 5-fold CV (black bars: 95% interval)")
            ax.set_title("Post-processing on soundscapes (settings fixed in advance)")
            ax.legend(loc="lower right")
            plt.tight_layout(); plt.savefig(OUT / "reports" / "graph2_postprocessing.png", dpi=150); plt.close()

            RUN["results"] = RES.round(4).astype(str).to_dict()
            RUN["paired"] = PAIRED.astype(str).to_dict("records")
            save_run()

# ## Summary: how to read the results
# 
# - **Graph 1 / main table:** does any variant beat **V0** on soundscapes? Check the paired table: a variant only counts as better if `real?` is **yes**.
# - **Your two ideas:**
#   - *Number of prototypes:* V1 (more background prototypes) and V2 (more prototypes per bird).
#   - *Embedding:* V4 (adapter) and V5 (noise augmentation).
# - **Forgetting check:** V3. If freezing AudioProtoPNet's prototypes helps, adapting them was hurting.
# - **Graph 2:** whether smoothing and the file boost help. They need no training, so they can be added to any model.
# - **Fine-tuning table:** how much the soundscape fine-tuning adds over focal-only training.
# - **Per-species table:** which birds are hard. Note whether AudioProtoPNet does better on them.
def stage_25():
    global better
    # ── Summary ─────────────────────────────────────────────────────────────────────
    if "RES" in globals():
        print("RESULTS (bird classes, macro ROC-AUC):")
        show(RES[["soundscape AUC (CV)", "species (soundscape)", "soundscape 95%", "focal clip AUC", "focal 95%"]].round(4))
    if "PAIRED" in globals() and len(PAIRED):
        print("\nPaired comparisons:")
        show(PAIRED)
        better = PAIRED[(PAIRED["real?"] == "yes") & (PAIRED["soundscape diff"].astype(float) > 0)]
        print("\nreal soundscape improvements:", ", ".join(better["comparison"]) if len(better) else "none")
    print("\nminutes per stage:", {k: round(v / 60, 1) for k, v in RUN["stage_seconds"].items()})
    print("peak GPU GB:", RUN.get("peak_gpu_gb"))
    print("windows recomputed in fp32:", FP32_REDO["windows"])
    print(f"\nOutputs (tables, graphs, predictions): {OUT / 'reports'}")

def run():
    """Run the workflow in notebook order; launch via main.py in a fresh process."""
    stage_02()
    stage_03()
    stage_04()
    stage_05()
    stage_07()
    stage_09()
    stage_11()
    stage_13()
    stage_15()
    stage_17()
    stage_19()
    stage_21()
    stage_23()
    stage_25()
