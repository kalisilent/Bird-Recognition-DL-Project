from birdclef.models.v3.slot_attention import SlotAttention
"""Notebook-derived workflow. Models live in models/; stages retain original execution order.
See docs/implementation.md for provenance and runtime limitations.
"""

# ## Sources
# 
# | Tag | Source | Used for |
# |---|---|---|
# | **[APN]** | Heinrich, Sick & Scholz, *AudioProtoPNet*, arXiv:2404.10420 | Frozen backbone, prototype head, losses, learning rates |
# | **[ASL]** | Ridnik et al., *Asymmetric Loss*, ICCV 2021 | Classification loss |
# | **[ADP]** | Houlsby et al., *Parameter-Efficient Transfer Learning for NLP*, ICML 2019 | Adapter |
# | **[SE]** | Hu, Shen & Sun, *Squeeze-and-Excitation Networks*, CVPR 2018 | Channel gate (reduction 16) |
# | **[SA]** | Locatello et al., *Object-Centric Learning with Slot Attention*, NeurIPS 2020 | Slot attention (3 iterations, GRU + MLP update, learning rate 4×10⁻⁴) |
# | **[DETR]** | Carion et al., *End-to-End Object Detection with Transformers*, ECCV 2020 | Matching each slot to a target or to "nothing" |
# | **[KD]** | Hinton, Vinyals & Dean, *Distilling the Knowledge in a Neural Network*, 2015 | Distillation from AudioProtoPNet's full head |
# | **[P26]** | Miyaguchi, Gustineli & Cheung, arXiv:2607.14474 | Benchmarks (step 1) |
# 
# **Our own choices [ours]:**
# - the competition gate: a match only counts where it beats the background, with sharpness τ = 0.05;
# - 8 k-means background prototypes and 6 background slots;
# - the diversity loss;
# - the distillation weight of 0.5;
# - 6 slots per clip with reconstruction weight 1 in SLOT;
# - k-means on the 8 most distinctive and the 8 most typical patches per window.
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

    @dataclass
    class Config:
        # ---------------- run control ----------------
        run_name: str = "focal_v3b"
        seed: int = 42
        pilot: bool = True            # True = small end-to-end check (~30-45 min). Set False for the real run.
        stop_after: str = ""
        resume_from: str = ""

        # ---------------- audio / windows (must match step 1) ----------------
        sr: int = 32000
        win_s: int = 5
        focal_test_frac: float = 0.10
        train_windows_per_file: int = 2
        test_windows_per_file: int = 6

        # ---------------- AudioProtoPNet  [APN] ----------------
        apn_model_id: str = "DBD-research-group/AudioProtoPNet-5-BirdSet-XCL"
        apn_n_fft: int = 2048
        apn_hop: int = 256
        apn_n_mels: int = 256
        apn_top_db: float = 80.0
        apn_mean: float = -13.369
        apn_std: float = 13.162

        # ---------------- training  [APN] unless marked ----------------
        batch_size: int = 64
        epochs: int = 5
        lr_prototypes: float = 0.005         # [v1/v2]
        lr_heads: float = 5e-4
        lr_slots: float = 4e-4               # [SA] slot-attention learning rate
        weight_decay: float = 1e-4
        warmup_frac: float = 0.05
        ortho_lambda: float = 1.0
        asl_gamma_neg: float = 4.0           # [ASL]
        asl_gamma_pos: float = 1.0
        asl_clip: float = 0.05
        J: int = 5                           # prototypes per class

        # ---------------- our additions  [ours] ----------------
        adapter_dim: int = 128               # [ADP]
        se_reduction: int = 16               # [SE]
        n_bg_static: int = 8                 # k-means background prototypes (BG-K)
        n_bg_slots: int = 6                  # slot-attention background slots (BG-S)
        slot_dim: int = 256                  # [SA]
        slot_iters: int = 3                  # [SA]
        gate_tau: float = 0.05               # sharpness of "a bird match counts only where it beats background"
        div_lambda: float = 1.0              # keeps background prototypes apart (prevents collapse)
        kd_lambda: float = 0.5               # distillation weight (DIST)
        n_slots_cls: int = 6                 # slots per clip in the slot classifier (SLOT)
        rec_lambda: float = 1.0              # unsupervised reconstruction weight in SLOT
        kmeans_windows_per_class: int = 20   # windows per class for k-means prototypes
        kmeans_bg_windows: int = 600         # windows for k-means background
        variants: tuple = ("V0", "V3", "V4", "SE", "KMS", "KMU", "BGK", "BGS", "SLOT", "DIST", "BEST")

        # ---------------- evaluation ----------------
        n_boot: int = 1000
        workers: int = 4


    # What each variant is (all on the same frozen AudioProtoPNet backbone, trained together in one pass)
    VARIANTS = {'V0': {'name': 'V0 APN prototypes, adapted', 'proto': 'apn', 'frozen': False, 'adapter': False, 'se': False, 'bg': 'none'}, 'SE': {'name': 'SE squeeze-excitation', 'proto': 'apn', 'frozen': False, 'adapter': False, 'se': True, 'bg': 'none'}, 'BGS': {'name': 'BGS V4 + slot-attention background', 'proto': 'apn', 'frozen': False, 'adapter': True, 'se': False, 'bg': 'slots'}, 'SLOT': {'name': 'SLOT slot attention + matching loss', 'proto': 'slots', 'frozen': False, 'adapter': False, 'se': False, 'bg': 'none'}}

    CFG = Config()
    if os.environ.get("BIRDCLEF_CFG"):
        CFG = replace(CFG, **json.loads(os.environ["BIRDCLEF_CFG"]))
    if TEST_MODE:
        CFG = replace(CFG, pilot=True, workers=0, batch_size=8, epochs=1, n_boot=50, test_windows_per_file=2,
                      adapter_dim=16, slot_dim=32, kmeans_windows_per_class=4, kmeans_bg_windows=20)
    elif CFG.pilot:
        CFG = replace(CFG, epochs=1, n_boot=200)
    if os.environ.get("BIRDCLEF_CFG"):
        CFG = replace(CFG, **json.loads(os.environ["BIRDCLEF_CFG"]))
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in CFG.variants}
    PILOT_FOCAL_PER_CLASS = 6 if CFG.pilot else None
    print(json.dumps(asdict(CFG), indent=1, default=str)[:2500])
    print(pd.DataFrame(VARIANTS).T.fillna("").to_string())

def stage_04():
    global CFG, COMP, OUT, RUN, RUN_RECORD_PATH, STAGE_ORDER, STEP1, Stage, _input_tree, dst, f, find_competition_dir, find_step1_dir, hits, n, run_stage, save_run, src, sub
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


    def find_step1_dir():
        """Output folder of the step 1 notebook (attach it: Add Input -> Your Work -> the step 1 notebook)."""
        for p in [os.environ.get("STEP1_DIR", "")] + sorted(glob.glob("/kaggle/input/**/focal_v3a", recursive=True)):
            if p and Path(p, "reports", "split.json").exists():
                return Path(p)
        return None


    STEP1 = find_step1_dir()
    OUT = Path(os.environ.get("BIRDCLEF_OUT", "/kaggle/working/focal_v3b" if ON_KAGGLE else "focal_v3b"))
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("cache", "models", "reports"):
        (OUT / sub).mkdir(exist_ok=True)

    # Resume: copy a previous session's outputs (attached as an input) so finished stages are skipped.
    # resume_from = "auto" finds an attached step 2 output (folder focal_v3b) by itself.
    if CFG.resume_from == "auto":
        hits = [h for h in sorted(glob.glob("/kaggle/input/**/focal_v3b", recursive=True)) if Path(h, "models").exists()]
        CFG = replace(CFG, resume_from=hits[0] if hits else "")
        print("resume_from = auto ->", CFG.resume_from or "no attached step 2 output found")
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


    STAGE_ORDER = ["1_metadata", "2_split", "3_windows", "4_model", "5_init", "6_train", "7_predict", "8_eval"]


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

# ## Stages 2–3 · Split and windows
# 
# - **Split:** one fixed split by whole recording. For each species, 10% of its recordings go to the test; every species with at least 2 recordings gets at least 1 test recording. Species with a single recording stay in training.
# - **Source:** we note whether each recording comes from **Xeno-canto** or **iNaturalist**, so the results can be broken down by source.
# - **Windows:** we cut 5-second windows, 2 per training recording and up to 6 per test recording, spread evenly. A test clip's score is the maximum over its windows.
# - **Labels:** the primary species counts as present. Secondary species are counted as present when scoring the test, and ignored when training the heads, since we don't know whether they're audible in a given window.
def stage_09():
    global SPLIT, clean_outputs_if_mismatch, focal_split, focal_used, fu, idx, keep, lab, n_bird, n_sp, p, part, rng, source_of, split_path, tab, want
    # ── Stage 2 · Focal split ───────────────────────────────────────────────────────
    # Each species: 10% of its recordings (at least 1 if it has >= 2) go to the test; species with a single recording
    # stay in training only. Whole recordings, never windows, are split.

    def focal_split(df, seed):
        rng = np.random.default_rng(seed)
        part = pd.Series("train", index=df.index)
        for lab, idx in df.groupby("primary_label").groups.items():
            idx = rng.permutation(np.array(idx))
            if len(idx) >= 2:
                part[idx[:max(1, int(round(len(idx) * CFG.focal_test_frac)))]] = "test"
        return part


    def source_of(row):
        col = str(row.get("collection", "") or "")
        if col and col.lower() != "nan":
            return "Xeno-canto" if col.upper().startswith("XC") else ("iNaturalist" if "nat" in col.lower() else col)
        name = Path(str(row["filename"])).name.lower()
        return "Xeno-canto" if name.startswith("xc") else ("iNaturalist" if name.startswith("inat") else "other")


    def clean_outputs_if_mismatch(split_path, reason_ok):
        """If the saved outputs come from a different kind of run (pilot vs full, or another split), delete them so
        nothing from the old run is reused. File durations are kept (they never change)."""
        if not split_path.exists() or reason_ok(json.loads(split_path.read_text())):
            return
        print("Saved outputs in", OUT, "are from a different run (pilot vs full, or another split): deleting them "
              "and starting fresh.")
        keep = OUT / "cache" / "focal_durations.csv"
        kept = keep.read_bytes() if keep.exists() else None
        for sub in ("cache", "models", "reports"):
            raise ValueError("Saved run is incompatible; choose a new --output folder")
            (OUT / sub).mkdir(parents=True, exist_ok=True)
        if kept is not None:
            keep.write_bytes(kept)


    if run_stage("2_split"):
        with Stage("2_split"):
            split_path = OUT / "reports" / "split.json"
            if STEP1 is not None:
                want = json.loads((STEP1 / "reports" / "split.json").read_text())["hash"]
                clean_outputs_if_mismatch(split_path, lambda old: old.get("hash") == want)
            else:
                clean_outputs_if_mismatch(split_path, lambda old: old.get("pilot") == CFG.pilot)
            if STEP1 is not None:   # use exactly the step 1 split (and its cached file durations)
                shutil.copy2(STEP1 / "reports" / "split.json", split_path)
                if (STEP1 / "cache" / "focal_durations.csv").exists():
                    shutil.copy2(STEP1 / "cache" / "focal_durations.csv", OUT / "cache" / "focal_durations.csv")
                print("step 1 outputs found:", STEP1)
            else:
                print("step 1 outputs NOT attached: the same split is rebuilt from the same rule, but the baseline "
                      "comparison at the end will be missing. Attach the step 1 notebook's output to get it.")
            if split_path.exists():
                SPLIT = json.loads(split_path.read_text())
                print("re-using saved split", SPLIT["hash"])
            else:
                part = focal_split(focal, CFG.seed)
                if PILOT_FOCAL_PER_CLASS:
                    rng = np.random.default_rng(CFG.seed)
                    keep = []
                    for (lab, p), idx in focal.groupby([focal["primary_label"], part]).groups.items():
                        keep.extend(rng.permutation(np.array(idx))[: PILOT_FOCAL_PER_CLASS if p == "train" else 2])
                    part = part[sorted(keep)]
                SPLIT = {"focal": {focal.at[i, "filename"]: p for i, p in part.items()}, "seed": CFG.seed,
                         "pilot": CFG.pilot}
                SPLIT["hash"] = stable_hash(SPLIT)
                split_path.write_text(json.dumps(SPLIT, indent=1))
            RUN["split_hash"] = SPLIT["hash"]
            focal["part"] = focal["filename"].map(SPLIT["focal"])
            focal["source"] = [source_of(r) for _, r in focal.iterrows()]
            fu = focal[focal["part"].notna()].reset_index(drop=True)
            tab = pd.crosstab([fu["part"]], [fu["source"]], margins=True)
            show(tab)
            n_sp = fu.groupby("part")["primary_label"].nunique()
            n_bird = fu[fu["primary_label"].map(lambda c: TAXON[CIDX[c]] == "Aves")].groupby("part")["primary_label"].nunique()
            print(f"species with recordings: train {n_sp.get('train', 0)}, test {n_sp.get('test', 0)} "
                  f"(birds: train {n_bird.get('train', 0)}, test {n_bird.get('test', 0)})")
            RUN["split"] = {"files": tab.astype(int).to_dict(), "species": n_sp.to_dict()}
            focal_used = fu

def stage_10():
    global FIDX, F_PART, F_PRIMARY, F_SECOND, F_SOURCE, IS_BIRD, M, NW, ROWS, TEST_FILES, W, Y, audio_seconds, bad, cap, dur, dur_path, ex, f, fb, i, ks, n, new, r, rows, secs, todo, w_
    # ── Stage 3 · Windows and labels ────────────────────────────────────────────────

    def audio_seconds(path):
        try:
            i = sf.info(path)
            return i.frames / i.samplerate
        except Exception:
            return float("nan")


    IS_BIRD = TAXON == "Aves"

    if run_stage("3_windows"):
        with Stage("3_windows"):
            fb = focal_used.copy()
            dur_path = OUT / "cache" / "focal_durations.csv"
            dur = pd.read_csv(dur_path) if dur_path.exists() else pd.DataFrame({"filename": [], "seconds": []})
            todo = sorted(set(fb["filename"]) - set(dur["filename"]))
            if todo:
                with ThreadPoolExecutor(16) as ex:
                    secs = list(ex.map(audio_seconds, [str(COMP / "train_audio" / f) for f in todo]))
                new = pd.DataFrame({"filename": todo, "seconds": secs})
                dur = new if dur.empty else pd.concat([dur, new], ignore_index=True)
                dur.to_csv(dur_path, index=False)
            fb["seconds"] = fb["filename"].map(dict(zip(dur["filename"], dur["seconds"])))
            bad = fb["seconds"].isna().sum()
            fb = fb[fb["seconds"].notna()].reset_index(drop=True)
            if bad:
                print(f"{bad} unreadable files skipped")

            rows = []
            for i, r in fb.iterrows():
                n = max(1, int(np.floor(r.seconds / WIN + 0.5)))
                cap = CFG.train_windows_per_file if r.part == "train" else CFG.test_windows_per_file
                ks = np.unique(np.linspace(0, n - 1, min(cap, n)).round().astype(int))
                rows += [(r.filename, r.path, int(k * WIN), r.part, i) for k in ks]
            W = pd.DataFrame(rows, columns=["filename", "path", "start_s", "part", "fidx"])
            NW = len(W)
            FIDX = W["fidx"].to_numpy()
            F_PRIMARY = fb["primary_label"].map(CIDX).to_numpy()
            F_SECOND = [[CIDX[c] for c in s] for s in fb["secondary"]]
            F_SOURCE = fb["source"].to_numpy()
            F_PART = fb["part"].to_numpy()

            # training targets per window: primary = 1, secondary = unknown (masked), others = 0
            Y = np.zeros((NW, C), np.float32)
            M = np.ones((NW, C), np.float32)
            Y[np.arange(NW), F_PRIMARY[FIDX]] = 1
            for w_, f in enumerate(FIDX):
                M[w_, F_SECOND[f]] = 0
            ROWS = {"train": np.flatnonzero(W["part"].to_numpy() == "train"),
                    "test": np.flatnonzero(W["part"].to_numpy() == "test")}
            TEST_FILES = np.unique(FIDX[ROWS["test"]])
            show(pd.DataFrame({"windows": {k: len(v) for k, v in ROWS.items()},
                               "recordings": {k: len(np.unique(FIDX[v])) for k, v in ROWS.items()}}))
            RUN["windows"] = {k: int(len(v)) for k, v in ROWS.items()}

# ## Stage 4 · Model parts
# 
# - **The backbone** is frozen. It's AudioProtoPNet's ConvNeXt, giving a feature map of about 8 × 19 patches × 1,024 numbers.
# - **The heads:**
#   - **ProtoHead:** AudioProtoPNet's prototype head, with options for an adapter, squeeze-excitation, frozen prototypes, and background that competes with the class prototypes.
#   - **SlotClassifier:** slot attention + matching loss.
# - **How competition works:** at each patch, a class prototype's match is multiplied by `sigmoid((class similarity − best background similarity) / 0.05)`. Where the background explains a patch better, the bird match is switched off. This is what gives the background prototypes a training signal on focal clips, which they didn't get in v1/v2.
def stage_12():
    global FP32_REDO, FeatureNet, FileWindows, WindowItems, amp_ctx, batches_by_file, features, load_apn
    # ── Stage 4 · Model parts: frozen AudioProtoPNet backbone and the heads we compare ──

    class FileWindows(Dataset):
        """One item per file: (row numbers, [k, N] windows); a short file is decoded once, a long one read by seeking."""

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
            m = _APN([c for c in CLASSES if TAXON[CIDX[c]] == "Aves"][:-2] + ["xxx1", "xxx2"])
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
        """Backbone feature map in fp16; windows whose fp16 result overflows are recomputed in fp32."""
        wave = torch.nan_to_num(wave.to(DEVICE, non_blocking=True))
        with amp_ctx():
            f = FEAT(wave).float()
        bad = ~torch.isfinite(f).flatten(1).all(1)
        if bad.any():
            f[bad] = FEAT(wave[bad]).float()
            FP32_REDO["windows"] += int(bad.sum())
        return f

def stage_13():
    global APN_COLS, APN_HEAD, APN_IDX, APN_KNOWS, D, FEAT, FEAT_NET, PV, ProtoHead, SlotClassifier, apn, asl_masked, f0, head_loss, id2label, lab2id, p_
    from birdclef.models.v3.prototype import ProtoHead
    from birdclef.models.v3.bird_slots import SlotClassifier
    # ── Stage 4b · The heads ────────────────────────────────────────────────────────













    def asl_masked(logits, y, m):
        """[ASL] asymmetric loss, masked; sum over classes, mean over samples."""
        xp = torch.sigmoid(logits.float())
        xn = (1 - xp + CFG.asl_clip).clamp(max=1)
        lp, ln = y * torch.log(xp.clamp(min=1e-8)), (1 - y) * torch.log(xn.clamp(min=1e-8))
        pt = xp * y + xn * (1 - y)
        gamma = CFG.asl_gamma_pos * y + CFG.asl_gamma_neg * (1 - y)
        return ((-(lp + ln) * (1 - pt) ** gamma) * m).sum() / max(len(y), 1)


    def head_loss(v, head, feat, y, m, teacher=None):
        if isinstance(head, SlotClassifier):
            return head.train_loss(feat, y, m)
        logits = head(feat)
        loss = asl_masked(logits, y, m) + head.extra_loss()
        if VARIANTS[v].get("kd") and teacher is not None:                      # distillation from APN's full head
            kn = torch.as_tensor(APN_KNOWS, device=logits.device)
            loss = loss + CFG.kd_lambda * F.binary_cross_entropy_with_logits(
                logits[:, kn], teacher[:, kn], reduction="none").sum(1).mean()
        return loss


    if run_stage("4_model"):
        with Stage("4_model"):
            seed_all(CFG.seed)
            apn, id2label = load_apn()
            apn = apn.to(DEVICE).eval()
            for p_ in apn.parameters():
                p_.requires_grad_(False)
            lab2id = {v.lower(): k for k, v in id2label.items()}
            APN_IDX = np.array([lab2id.get(c.lower(), -1) for c in CLASSES])
            APN_KNOWS = APN_IDX >= 0
            APN_COLS = torch.from_numpy(np.where(APN_KNOWS, APN_IDX, 0)).to(DEVICE)
            APN_HEAD = apn.head
            FEAT_NET = FeatureNet(apn.model.backbone).to(DEVICE).eval()
            FEAT = nn.DataParallel(FEAT_NET) if N_GPU > 1 else FEAT_NET
            f0 = features(torch.zeros(1, N))
            D = int(f0.shape[1])
            print(f"AudioProtoPNet knows {APN_KNOWS[IS_BIRD].sum()} of {IS_BIRD.sum()} birds; feature map {tuple(f0.shape[1:])}")
            PV = apn.head.prototype_vectors.detach().float().cpu()[:, :D, 0, 0]    # [9736*5, D], class = index // 5

# ## Stage 5 · Where the prototypes start
# 
# - **AudioProtoPNet's prototypes:** copied for the species it knows.
# - **K-means prototypes:** for each species, we take its training windows and, in each one, the 8 patches *least* like the rest of the window (likely the call). K-means on those patches gives 5 prototypes per species.
# - **K-means background:** the 8 patches *most* like the rest of their window (likely background), clustered into 8 different patterns. This is a diverse start instead of v2's near-identical copies.
def stage_15():
    global BG_INIT, DIST_P, FROM_APN, INIT_APN, INIT_KM, J, KM_FROZEN, TYP_P, bg_rows, bgc, build_head, c, dist, f, g, i, k8, km, make_optimizer, need, pick, r, rng, rows_c, rr, sim_to_mean, spherical_kmeans, tr, tr_prim, typ, x
    # ── Stage 5 · Where prototypes start: AudioProtoPNet's, k-means, background ─────

    @torch.no_grad()
    def spherical_kmeans(X, k, iters=25, seed=0):
        """k-means with cosine similarity on unit vectors (k-means++ start). X [n, D] -> centroids [k, D]."""
        X = F.normalize(X.to(DEVICE).float(), dim=1)
        g = torch.Generator(device="cpu").manual_seed(seed)
        if len(X) <= k:
            reps = X[torch.arange(k) % len(X)]
            return F.normalize(reps + 0.01 * torch.randn(reps.shape, generator=g).to(DEVICE), dim=1).cpu()
        cent = X[torch.randint(len(X), (1,), generator=g).item()][None]
        for _ in range(k - 1):                                                     # k-means++
            d = (1 - (X @ cent.T).amax(1)).clamp_min(0) + 1e-9
            cent = torch.cat([cent, X[torch.multinomial(d.cpu(), 1, generator=g).item()][None]])
        for _ in range(iters):
            a = (X @ cent.T).argmax(1)
            for j in range(k):
                sel = X[a == j]
                if len(sel):
                    cent[j] = F.normalize(sel.mean(0), dim=0)
        return cent.cpu()


    if run_stage("5_init"):
        with Stage("5_init"):
            rng = np.random.default_rng(CFG.seed)
            tr = ROWS["train"]
            tr_prim = F_PRIMARY[FIDX[tr]]
            pick = {c: rng.permutation(tr[tr_prim == c])[: CFG.kmeans_windows_per_class] for c in range(C)}
            bg_rows = rng.permutation(tr)[: CFG.kmeans_bg_windows]
            need = np.unique(np.concatenate([*pick.values(), bg_rows]))
            DIST_P, TYP_P = {}, {}
            for rr, x in batches_by_file(need, CFG.batch_size):
                f = F.normalize(features(x).flatten(2), dim=1)                      # [B, D, N]
                sim_to_mean = (f * F.normalize(f.mean(2, keepdim=True), dim=1)).sum(1)   # [B, N]
                k8 = min(8, sim_to_mean.shape[1])
                dist = sim_to_mean.topk(k8, dim=1, largest=False).indices          # most distinctive patches (calls)
                typ = sim_to_mean.topk(k8, dim=1).indices                          # most typical patches (background)
                for i, r in enumerate(rr):
                    DIST_P[r] = f[i][:, dist[i]].T.cpu()
                    TYP_P[r] = f[i][:, typ[i]].T.cpu()
            J = CFG.J
            g = torch.Generator().manual_seed(CFG.seed)
            INIT_KM = torch.randn(C * J, D, generator=g) * 0.01
            INIT_APN = INIT_KM.clone()
            FROM_APN = torch.zeros(C * J, dtype=torch.bool)
            for c in range(C):
                rows_c = pick[c]
                if len(rows_c):
                    km = spherical_kmeans(torch.cat([DIST_P[r] for r in rows_c]), J, seed=CFG.seed + c)
                    INIT_KM[c * J:(c + 1) * J] = km
                    INIT_APN[c * J:(c + 1) * J] = km
                if APN_KNOWS[c]:
                    INIT_APN[c * J:(c + 1) * J] = PV[APN_IDX[c] * 5: APN_IDX[c] * 5 + J]
                    FROM_APN[c * J:(c + 1) * J] = True
            BG_INIT = spherical_kmeans(torch.cat([TYP_P[r] for r in bg_rows]), CFG.n_bg_static, seed=CFG.seed)
            KM_FROZEN = torch.ones(C * J, dtype=torch.bool)
            print(f"prototype starts: {int(FROM_APN.sum())} copied from AudioProtoPNet, the rest from k-means of each "
                  f"class's most distinctive patches ({len(need)} windows encoded); {CFG.n_bg_static} k-means background "
                  f"prototypes from typical patches")
            bgc = F.normalize(BG_INIT, dim=1) @ F.normalize(BG_INIT, dim=1).T
            print(f"k-means background prototypes: mean cosine between them "
                  f"{bgc[~torch.eye(len(bgc), dtype=torch.bool)].mean():.3f} (v2's collapsed ones: 0.889)")


    def build_head(v):
        s = VARIANTS[v]
        if s["proto"] == "slots":
            return SlotClassifier(D, cfg=CFG, n_classes=C).to(DEVICE)
        init = INIT_APN if s["proto"] == "apn" else INIT_KM
        frozen = (FROM_APN if s["proto"] == "apn" else KM_FROZEN) if s["frozen"] else None
        return ProtoHead(D, init, frozen, adapter=s["adapter"], se=s["se"], bg=s["bg"],
                         bg_init=BG_INIT if s["bg"] == "static" else None, cfg=CFG, n_classes=C).to(DEVICE)


    def make_optimizer(head, steps):
        proto_params = [p for n, p in head.named_parameters() if n in ("protos", "bg_protos")]
        slot_params = [p for n, p in head.named_parameters() if n.startswith("slots.") or n.startswith("slot_out")
                       or isinstance(head, SlotClassifier)]
        other = [p for p in head.parameters() if all(p is not q for q in proto_params + slot_params)]
        groups = [g for g in ({"params": other, "lr": CFG.lr_heads}, {"params": proto_params, "lr": CFG.lr_prototypes},
                              {"params": slot_params, "lr": CFG.lr_slots}) if g["params"]]
        opt = torch.optim.AdamW(groups, weight_decay=CFG.weight_decay)
        warm = max(1, int(CFG.warmup_frac * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s_: min(1.0, (s_ + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s_ / max(steps, 1)))))
        return opt, sched

# ## Stage 6 · Training
# 
# All variants train together on the focal training windows: 5 epochs, a batch of 64, AdamW with cosine schedule [APN]. For each batch, the backbone runs **once**. For DIST and BEST, AudioProtoPNet's full original head also gives the teacher's answers. A checkpoint is saved every epoch.
# 
# After training, the notebook re-runs the collapse check on BGK's background prototypes.
def stage_17():
    global HEADS, c_, h, p, q, sv, teacher_probs, train_all, v
    # ── Stage 6 · Train every variant in one pass over the focal training clips ──────

    @torch.no_grad()
    def teacher_probs(feat):
        """AudioProtoPNet's own full head (all ~48,700 prototypes) = the teacher for DIST / BEST, in chunks of 8."""
        out = []
        for i in range(0, len(feat), 8):
            with amp_ctx():
                o = APN_HEAD(feat[i:i + 8])[0].float()
            if not torch.isfinite(o).all():
                o = APN_HEAD(feat[i:i + 8].float())[0].float()
            out.append(o[:, APN_COLS])
        return torch.sigmoid(torch.cat(out))


    def train_all():
        done = {v: OUT / "models" / f"{v}.pt" for v in VARIANTS}
        heads = {v: build_head(v) for v in VARIANTS}
        if all(p.exists() for p in done.values()):
            for v, h in heads.items():
                h.load_state_dict(torch.load(done[v], map_location=DEVICE, weights_only=True))
            print("all variants already trained, loaded")
            return heads
        rows = ROWS["train"]
        loader = DataLoader(WindowItems(rows), CFG.batch_size, shuffle=True, drop_last=True, num_workers=CFG.workers,
                            persistent_workers=CFG.workers > 0, prefetch_factor=4 if CFG.workers else None)
        steps = CFG.epochs * len(loader)
        opts = {v: make_optimizer(h, steps) for v, h in heads.items()}
        state_path = OUT / "models" / "train_state.pt"
        start = 1
        if state_path.exists():
            st = torch.load(state_path, map_location=DEVICE, weights_only=False)
            for v in heads:
                heads[v].load_state_dict(st["heads"][v])
                opts[v][0].load_state_dict(st["opt"][v]); opts[v][1].load_state_dict(st["sched"][v])
            start = st["epoch"] + 1
            print(f"resuming at epoch {start}")
        Yt, Mt = torch.from_numpy(Y).to(DEVICE), torch.from_numpy(M).to(DEVICE)
        need_teacher = any(s.get("kd") for s in VARIANTS.values())
        # the teacher's answers were already computed in step 1 (cache/apn_pub.npy, same windows): reuse them; computing
        # AudioProtoPNet's full head again would add about an hour per epoch
        TEACHER = None
        if need_teacher and STEP1 is not None:
            tp, dp = STEP1 / "cache" / "apn_pub.npy", STEP1 / "cache" / "apn_done.npy"
            if tp.exists() and dp.exists():
                t_arr, t_done = np.load(tp, mmap_mode="r"), np.load(dp)
                if t_arr.shape == (NW, C) and t_done[rows].all():
                    TEACHER = torch.from_numpy(np.asarray(t_arr, np.float16)).to(DEVICE)
                    print("teacher answers reused from step 1")
            if TEACHER is None:
                print("step 1 teacher cache not usable: the teacher is computed during training (slower)")
        print(f"training {len(heads)} variants together: {len(rows):,} focal windows/epoch, {CFG.epochs} epochs, "
              f"{len(loader)} batches/epoch{', with the AudioProtoPNet teacher' if need_teacher else ''}")
        for ep in range(start, CFG.epochs + 1):
            t0 = time.time()
            tot, skipped, n = defaultdict(float), defaultdict(int), 0
            for h in heads.values():
                h.train()
            for wave, r in loader:
                r = r.to(DEVICE)
                y, m = Yt[r], Mt[r]
                feat = features(wave)
                teacher = None if not need_teacher else (TEACHER[r].float() if TEACHER is not None else teacher_probs(feat))
                for v, h in heads.items():
                    loss = head_loss(v, h, feat, y, m, teacher)
                    if not torch.isfinite(loss):
                        skipped[v] += 1
                        continue
                    opt, sched = opts[v]
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(h.parameters(), 5.0)
                    opt.step(); sched.step()
                    tot[v] += loss.item()
                n += 1
            print(f"  epoch {ep}/{CFG.epochs} ({(time.time() - t0) / 60:.1f} min) loss: "
                  + "  ".join(f"{v} {tot[v] / max(n, 1):.3f}" for v in heads)
                  + (f"  skipped: {dict(skipped)}" if skipped else ""))
            torch.save({"heads": {v: h.state_dict() for v, h in heads.items()},
                        "opt": {v: o[0].state_dict() for v, o in opts.items()},
                        "sched": {v: o[1].state_dict() for v, o in opts.items()}, "epoch": ep}, state_path)
        for v, h in heads.items():
            torch.save(h.state_dict(), done[v])
        state_path.unlink(missing_ok=True)
        return heads


    if run_stage("6_train"):
        with Stage("6_train"):
            seed_all(CFG.seed)
            HEADS = train_all()
            print("windows recomputed in fp32 after fp16 overflow:", FP32_REDO["windows"])
            # collapse check on the learned background prototypes (v2's were collapsed: mean cosine 0.889)
            for v, h in HEADS.items():
                if isinstance(h, ProtoHead) and h.bg == "static":
                    p = F.normalize(h.bg_protos.detach(), dim=1)
                    c_ = p @ p.T
                    sv = torch.linalg.svdvals(p) ** 2
                    q = sv / sv.sum()
                    print(f"{v}: background prototypes mean cosine {c_[~torch.eye(len(c_), dtype=torch.bool, device=c_.device)].mean():.3f}, "
                          f"effective rank {torch.exp(-(q * torch.log(q + 1e-12)).sum()):.2f} of {len(p)}")

# ## Stages 7–8 · Test and results
# 
# The test windows are scored, and every variant is compared with the step 1 benchmarks:
# - on the same test clips and the same birds (known to both AudioProtoPNet and Perch);
# - on the same metrics (clip AUC and top-1 accuracy, with 95% intervals);
# - with paired comparisons against **Perch v2 + linear probe**, **AudioProtoPNet as published** and **V0**.
# 
# **In the graph,** the red line marks the best benchmark: **a bar past the red line beats it.**
def stage_19():
    global OURS, TE, _, attn, d, f, ff, h, idx, mod, pos, pred_path, rr, share, slot_use, u, v, x
    # ── Stage 7 · Predict the focal test windows ────────────────────────────────────
    if run_stage("7_predict"):
        with Stage("7_predict"):
            pred_path = OUT / "reports" / "test_scores_ours.npz"
            TE = ROWS["test"]
            if pred_path.exists():
                d = np.load(pred_path)
                OURS = {k[7:]: d[k] for k in d.files if k.startswith("score__")}
                print("test predictions loaded")
            else:
                pos = {r: i for i, r in enumerate(TE)}
                OURS = {VARIANTS[v]["name"]: np.zeros((len(TE), C), np.float32) for v in HEADS}
                slot_use = defaultdict(list)
                for h in HEADS.values():
                    h.eval()
                with torch.no_grad():
                    for rr, x in batches_by_file(TE, CFG.batch_size * 2):
                        f = features(x)
                        idx = [pos[r] for r in rr]
                        for v, h in HEADS.items():
                            OURS[VARIANTS[v]["name"]][idx] = torch.sigmoid(h(f)).cpu().numpy()
                            mod = getattr(h, "slots", None)
                            if isinstance(mod, SlotAttention):          # how many slots does a clip really use?
                                ff = h.transform(f) if isinstance(h, ProtoHead) else f
                                _, attn = mod(ff.flatten(2).transpose(1, 2))
                                share = attn.mean(1)                     # [B, K] share of patches per slot
                                slot_use[v].append((share > 0.05).float().sum(1).cpu())
                np.savez(pred_path, rows=TE, **{"score__" + k: v for k, v in OURS.items()})
                for v, u in slot_use.items():
                    print(f"{v}: slots used per clip (share > 5% of patches): {torch.cat(u).mean():.2f} of "
                          f"{HEADS[v].slots.K}")
            print(f"{len(TE)} test windows scored by {len(OURS)} variants")

def stage_20():
    global RES, evaluate_v3
    from birdclef.evaluation.focal import evaluate_v3
    if run_stage("8_eval"):
        with Stage("8_eval"):
            RES = evaluate_v3(globals())


# ## Summary
# 
# Send me:
# - the RESULTS table;
# - the PAIRED COMPARISONS table;
# - the graph;
# - the collapse-check lines from Stage 6;
# - the "slots used per clip" lines from Stage 7.
def stage_22():
    print("ROC-AUC reports:", OUT / "reports")
    save_run()


def run():
    """Run the workflow in notebook order; launch via main.py in a fresh process."""
    stage_02()
    stage_03()
    stage_04()
    stage_05()
    stage_07()
    stage_09()
    stage_10()
    stage_12()
    stage_13()
    stage_15()
    stage_17()
    stage_19()
    stage_20()
    stage_22()
