"""Notebook-derived workflow. Models live in models/; stages retain original execution order.
See docs/implementation.md for provenance and runtime limitations.
"""

# ## Sources for every setting
# 
# | Tag | Source | Used for |
# |---|---|---|
# | **[APN]** | Heinrich, Sick & Scholz, *AudioProtoPNet: An interpretable deep learning model for bird sound classification*, arXiv:2404.10420 (Ecological Informatics 2025), and its official code `DBD-research-group/AudioProtoPNet` | Backbone (ConvNeXt-B), log-mel input (2048 FFT, hop 256, 256 mels, mean −13.369, std 13.162), 5 prototypes per class, cosine similarity + max over positions, non-negative class weights initialised at 1 with bias −2, asymmetric loss, orthogonality loss λ = 1.0, prototype learning rate 0.05, final-layer learning rate 5×10⁻⁴, AdamW with weight decay 10⁻⁴, cosine schedule with 5% warm-up, batch size 64, frozen backbone while training prototypes. Limitations we address: prototypes that capture background noise, partial repertoire coverage; future work: "using the method to find possible label noise". |
# | **[ASL]** | Ridnik et al., *Asymmetric Loss for Multi-Label Classification*, ICCV 2021 (defaults as in the APN code: γ⁻ = 4, γ⁺ = 1, clip 0.05) | Classification loss on human labels |
# | **[NS]** | Xie et al., *Self-training with Noisy Student*, CVPR 2020; Lee, *Pseudo-Label*, ICML-W 2013 | The self-labeling framework; confidence-based trust (variant B) |
# | **[P26]** | Miyaguchi, Gustineli & Cheung, *Can Tokens Compete? Token Representations against Supervised CNN Backbones for BirdCLEF+ 2026*, arXiv:2607.14474 | Competition context; evaluation per 5 s window with macro ROC-AUC |
# | **[Y284]** | `github.com/y284/birdclef-2026` | Session-grouped split and the rule that classes with ≤ 10 focal files are never held out |
# 
# **Our own design choices (not from a paper; marked [ours] in the config):** the global head as a second view, the agreement trust rule, background prototypes, and the EMA prototype update from accepted pseudo-labels.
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
    global CFG, Config, PILOT_FOCAL_PER_CLASS
    # ── Stage 0b · Configuration ───────────────────────────────────────────────────
    # Each value has a source tag (see the table above). Change values here only.

    @dataclass
    class Config:
        # ---------------- run control ----------------
        run_name: str = "protoself_v1"
        seed: int = 42
        pilot: bool = True            # True = small end-to-end check (~30-60 min). Set False for the real run.
        stop_after: str = ""          # "" = run everything; or a stage name, e.g. "5_adapt", to end a session cleanly
        resume_from: str = ""         # folder of a previous run's output (attached as input), to continue from it

        # ---------------- audio ----------------
        sr: int = 32000
        win_s: int = 5

        # ---------------- split  [Y284; same rules as the first notebook] ----------------
        lss_test_frac: float = 0.20
        lss_dev_frac: float = 0.20
        focal_dev_frac: float = 0.10
        focal_test_frac: float = 0.10
        rare_clips: int = 10                 # [Y284] classes with <= 10 focal files are never held out
        unlabeled_protocol: str = "exclude_heldout_groups"

        # ---------------- which 5 s windows are used ----------------
        train_windows_per_file: int = 2      # focal training windows per file, spread evenly (bounds GPU time)
        eval_windows_per_file: int = 6       # focal dev/test windows per file (clip score = max over windows)
        max_unlabeled_files: int = 2000      # unlabeled soundscapes used for self-labeling (12 windows each); 0 = all

        # ---------------- AudioProtoPNet  [APN] ----------------
        apn_model_id: str = "DBD-research-group/AudioProtoPNet-5-BirdSet-XCL"
        apn_n_fft: int = 2048
        apn_hop: int = 256
        apn_n_mels: int = 256
        apn_top_db: float = 80.0
        apn_mean: float = -13.369
        apn_std: float = 13.162
        prototypes_per_class: int = 5        # [APN] J = 5
        n_background_prototypes: int = 5     # [ours] idea 3

        # ---------------- training the heads  [APN] ----------------
        batch_size: int = 64                 # [APN]
        lr_prototypes: float = 0.05          # [APN] prototype learning rate
        lr_heads: float = 5e-4               # [APN] final-layer learning rate (also used for the global head)
        weight_decay: float = 1e-4           # [APN]
        warmup_frac: float = 0.05            # [APN] cosine schedule with 5% warm-up
        ortho_lambda: float = 1.0            # [APN] orthogonality loss weight
        asl_gamma_neg: float = 4.0           # [ASL] as in the APN code
        asl_gamma_pos: float = 1.0
        asl_clip: float = 0.05
        adapt_epochs: int = 5                # [APN] uses 10 on 1.5 M clips; 5 here to bound GPU time

        # ---------------- self-labeling  [ours, NS] ----------------
        variants: tuple = ("A", "B", "C", "D")
        rounds: int = 2                      # self-labeling rounds (pool re-scored each round)
        epochs_per_round: int = 2
        pl_loss_weight: float = 1.0          # weight of the pseudo-label loss next to the human-label loss
        ema_eta: float = 0.10                # [ours] step size of the prototype update (variant D)
        ema_min_mass: float = 1.0            # [ours] a prototype moves only if accepted evidence adds up to this

        # ---------------- evaluation ----------------
        n_boot: int = 1000
        workers: int = 4                     # Kaggle has 4 CPU cores


    CFG = Config()
    if os.environ.get("BIRDCLEF_CFG"):
        CFG = replace(CFG, **json.loads(os.environ["BIRDCLEF_CFG"]))
    if TEST_MODE:
        CFG = replace(CFG, pilot=True, workers=0, batch_size=8, adapt_epochs=2, rounds=2, epochs_per_round=1,
                      n_boot=50, train_windows_per_file=2, eval_windows_per_file=2, max_unlabeled_files=12)
    elif CFG.pilot:
        CFG = replace(CFG, adapt_epochs=1, rounds=1, epochs_per_round=1, n_boot=200, max_unlabeled_files=100)
    if os.environ.get("BIRDCLEF_CFG"):   # optional JSON overrides (used by the test harness)
        CFG = replace(CFG, **json.loads(os.environ["BIRDCLEF_CFG"]))

    PILOT_FOCAL_PER_CLASS = 6 if CFG.pilot else None
    print(json.dumps(asdict(CFG), indent=1, default=str)[:2500])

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
    OUT = Path(os.environ.get("BIRDCLEF_OUT", "/kaggle/working/protoself_run" if ON_KAGGLE else "protoself_run"))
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


    STAGE_ORDER = ["1_metadata", "2_split", "3_windows", "4_model", "5_adapt", "6_first_test", "7_variants", "8_eval"]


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

# ## Stage 2 · Split the labeled data into train / dev / test
# 
# **Why three parts.** *Train* fits model weights. *Dev* is used for every decision: which checkpoint to keep, which teacher is reliable for which class, the go/no-go gate. *Test* is touched once, at the end, to compare A vs D2 vs E3. Using one set for both choosing and reporting would make the result look better than it is [HO §12].
# 
# **Labeled soundscapes** are split by **recording session (site + date)**, so windows from the same recording never land on both sides. The EDA showed labels are concentrated (site S22 has 40 of 66 files; 29 of 75 soundscape classes occur in one recording only), so a purely random split would leave many classes untestable. The greedy rule below assigns each session to the part that is furthest below its target size, with a bonus for covering classes that part has not seen yet.
# 
# **Focal recordings** are split by file. Classes with 10 or fewer focal files are always kept in training [Y284], because holding one out would leave nothing to learn from.
# 
# **Unlabeled pool.** Unlabeled soundscapes from the same sessions as dev/test files are excluded, so the dev/test results are not helped by having trained on audio from the same session [HO §9 step 3].
# 
# The split is saved to `split.json` and re-used on resume, so later sessions see exactly the same split. Its hash is stored in the run record.
def stage_09():
    global SPLIT, cap, cov, f, file_part, focal_split, focal_used, fpart, fr, greedy_group_split, group_part, held_groups, idx, keep, lab, multi_hot, n_pool_all, p, parts, pool, rng, shared_sites, split_path, test_cls
    # ── Stage 2 · Split ────────────────────────────────────────────────────────────

    def greedy_group_split(lss, fracs, seed):
        """Assign each recording session (group) to train/dev/test. Score = how far the part is below its target
        share of windows + 0.5 * share of the session's classes that the part has not seen yet."""
        rng = np.random.default_rng(seed)
        g = lss.groupby("group").agg(n=("labels", "size"), classes=("labels", lambda col: set().union(*map(set, col))))
        n_groups_with = defaultdict(int)
        for cs in g["classes"]:
            for c in cs:
                n_groups_with[c] += 1
        g["rarity"] = [sum(1.0 / n_groups_with[c] for c in cs) for cs in g["classes"]]
        g["tie"] = rng.random(len(g))
        order = g.sort_values(["rarity", "tie"], ascending=False).index
        total = g["n"].sum()
        target = {k: v * total for k, v in fracs.items()}
        size = {k: 0 for k in fracs}
        seen = {k: set() for k in fracs}
        out = {}
        for grp in order:
            cs, n = g.at[grp, "classes"], g.at[grp, "n"]
            best, best_score = "train", -1e9
            for part in fracs:
                if part != "train" and size[part] + n > target[part] * 1.25:
                    continue   # would overshoot this part by too much
                deficit = (target[part] - size[part]) / max(target[part], 1)
                new = len(cs - seen[part]) / max(len(cs), 1)
                score = deficit + 0.5 * new
                if score > best_score:
                    best, best_score = part, score
            out[grp] = best
            size[best] += n
            seen[best] |= cs
        return out


    def focal_split(focal, seed):
        rng = np.random.default_rng(seed)
        part = pd.Series("train", index=focal.index)
        for lab, idx in focal.groupby("primary_label").groups.items():
            idx = np.array(idx)
            if len(idx) <= CFG.rare_clips:
                continue
            idx = rng.permutation(idx)
            n_dev = max(1, int(round(len(idx) * CFG.focal_dev_frac)))
            n_test = max(1, int(round(len(idx) * CFG.focal_test_frac)))
            part[idx[:n_dev]] = "dev"
            part[idx[n_dev:n_dev + n_test]] = "test"
        return part


    with Stage("2_split"):
        split_path = OUT / "reports" / "split.json"
        if split_path.exists():
            SPLIT = json.loads(split_path.read_text())
            print("re-using saved split", SPLIT["hash"])
        else:
            fr = {"test": CFG.lss_test_frac, "dev": CFG.lss_dev_frac,
                  "train": 1 - CFG.lss_test_frac - CFG.lss_dev_frac}
            group_part = greedy_group_split(lss, fr, CFG.seed)
            fpart = focal_split(focal, CFG.seed)
            if PILOT_FOCAL_PER_CLASS:   # pilot: shrink every part, keep the class balance
                rng = np.random.default_rng(CFG.seed)
                keep = []
                for (lab, p), idx in focal.groupby([focal["primary_label"], fpart]).groups.items():
                    cap = PILOT_FOCAL_PER_CLASS if p == "train" else 2
                    keep.extend(rng.permutation(np.array(idx))[:cap])
                fpart = fpart[sorted(keep)]
            SPLIT = {"lss_groups": group_part, "focal": {focal.at[i, "filename"]: p for i, p in fpart.items()},
                     "seed": CFG.seed, "pilot": CFG.pilot}
            SPLIT["hash"] = stable_hash(SPLIT)
            split_path.write_text(json.dumps(SPLIT, indent=1))
        RUN["split_hash"] = SPLIT["hash"]

        lss["part"] = lss["group"].map(SPLIT["lss_groups"]).fillna("train")
        focal["part"] = focal["filename"].map(SPLIT["focal"])
        focal_used = focal[focal["part"].notna()].reset_index(drop=True)
        file_part = lss.drop_duplicates("filename").set_index("filename")["part"]
        scapes["part"] = scapes["filename"].map(file_part)            # NaN = no labels at all

        # unlabeled pool (files without labels), with the held-out-session exclusion
        held_groups = {g for g, p in SPLIT["lss_groups"].items() if p != "train"}
        pool = scapes[~scapes["labeled"]].copy()
        if CFG.unlabeled_protocol == "exclude_heldout_groups":
            pool = pool[~pool["group"].isin(held_groups)]
        n_pool_all = len(pool)
        cap = CFG.max_unlabeled_files or (300 if CFG.pilot else 0)
        if cap and len(pool) > cap:
            pool = pool.sample(cap, random_state=CFG.seed)
        pool = pool.sort_values("filename").reset_index(drop=True)
        print(f"unlabeled pool: {len(pool)} files used ({n_pool_all} eligible, "
              f"{(~scapes['labeled']).sum() - n_pool_all} excluded as same-session as dev/test)")

        # ---------- coverage report: how many positives each class has in each part ----------
        def multi_hot(lists):
            y = np.zeros((len(lists), C), np.int8)
            for i, v in enumerate(lists):
                y[i, [CIDX[c] for c in v if c in CIDX]] = 1
            return y

        cov = pd.DataFrame({"class": CLASSES, "name": NAME, "group": TAXON})
        for p in ("train", "dev", "test"):
            f = focal_used[focal_used["part"] == p]
            cov[f"focal_{p}"] = multi_hot([[a, *b] for a, b in zip(f["primary_label"], f["secondary"])]).sum(0)
            cov[f"lss_{p}"] = multi_hot(lss.loc[lss["part"] == p, "labels"]).sum(0)
        cov["any_train"] = cov["focal_train"] + cov["lss_train"]
        cov.to_csv(OUT / "reports" / "class_coverage.csv", index=False)

        parts = pd.DataFrame({
            p: {"labeled-soundscape windows": int((lss["part"] == p).sum()),
                "labeled-soundscape files": lss.loc[lss["part"] == p, "filename"].nunique(),
                "recording sessions": lss.loc[lss["part"] == p, "group"].nunique(),
                "focal files": int((focal_used["part"] == p).sum()),
                "classes with soundscape positives": int((cov[f"lss_{p}"] > 0).sum()),
                "classes with focal positives": int((cov[f"focal_{p}"] > 0).sum())}
            for p in ("train", "dev", "test")})
        show(parts)
        test_cls = cov["lss_test"] > 0
        print(f"\nclasses scoreable on test soundscapes: {int(test_cls.sum())} "
              f"(of which with no training positive anywhere: {int((test_cls & (cov['any_train'] == 0)).sum())})")
        print("\nscoreable test classes by animal group:")
        print(cov[test_cls].groupby("group").size().to_string())
        shared_sites = set(lss.loc[lss.part == "train", "site"]) & set(lss.loc[lss.part == "test", "site"])
        print(f"\nsites present in both train and test: {sorted(shared_sites)} "
              "(so the test measures new sessions, not new sites)")
        RUN["split_summary"] = parts.to_dict()

# ## Stage 3 · Which 5-second windows we use, and their targets (birds only)
# 
# Every model output is per **5-second window**, the competition's unit. The targets have one column per **bird species**, plus one extra column, **"no bird"**, which the background prototypes learn.
# 
# | Window type | Bird targets | "No bird" target |
# |---|---|---|
# | Focal recording of a bird (training) | main species = 1, other birds = 0, birds listed as *secondary* = ignored (we don't know which window they are in) | ignored (a focal window may be silence) |
# | Labeled soundscape window | exactly as annotated | 1 if no bird is annotated in the window, else 0 |
# | Unlabeled soundscape window | pseudo-label (Stages 6–7) | pseudo-label |
# 
# Focal training files contribute `train_windows_per_file` windows (spread evenly); dev/test files contribute up to `eval_windows_per_file`, and a file's score is its maximum over windows. Non-bird classes (frogs, insects, mammals, reptile) are left out entirely.
def stage_11():
    global BIDX, BIRD, BIRD_CODES, FIDX, FOCAL_COUNTS, FOCAL_EVAL, F_PRIMARY, F_SECOND, KIND, M, NB, NW, ROWS, W, Y, _, audio_seconds, birds, cap, dur, dur_path, ex, f, fb, i, k, kind, ks, lab_windows, lss_key, n, p, r, rows, secs, todo, yb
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
                rows += [("focal", r.filename, r.path, int(k * WIN), r.part, i) for k in ks]
            lab_windows = set(zip(lss["filename"], lss["start_s"]))
            for _, r in scapes[scapes["labeled"]].iterrows():
                for k in range(60 // WIN):
                    kind = "lss" if (r.filename, k * WIN) in lab_windows else "lss_unl"
                    rows.append((kind, r.filename, r.path, k * WIN, r.part, -1))
            for _, r in pool.iterrows():
                rows += [("pool", r.filename, r.path, k * WIN, "pool", -1) for k in range(60 // WIN)]
            W = pd.DataFrame(rows, columns=["kind", "filename", "path", "start_s", "part", "focal_idx"])
            NW = len(W)
            KIND, FIDX = W["kind"].to_numpy(), W["focal_idx"].to_numpy()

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
                M[r, F_SECOND[f]] = 0
                M[r, NB] = 0
            M[(KIND == "pool") | (KIND == "lss_unl")] = 0

            ROWS = {
                "train": np.flatnonzero(((KIND == "focal") | (KIND == "lss")) & (W.part == "train").to_numpy()),
                **{f"{k}_{p}": np.flatnonzero((KIND == k) & (W.part == p).to_numpy())
                   for k in ("focal", "lss") for p in ("dev", "test")},
                "pool": np.flatnonzero((KIND == "pool") | ((KIND == "lss_unl") & (W.part == "train").to_numpy())),
            }
            FOCAL_COUNTS = focal["primary_label"].value_counts()
            FOCAL_EVAL = np.array([FOCAL_COUNTS.get(c, 0) > CFG.rare_clips for c in BIRD_CODES])   # [Y284] rule
            show(pd.Series({k: len(v) for k, v in ROWS.items()}, name="windows").to_frame())
            print(f"{NB} bird classes; labeled soundscape windows without any bird: "
                  f"{int(Y[np.concatenate([ROWS['lss_dev'], ROWS['lss_test']]), NB].sum())} of "
                  f"{len(ROWS['lss_dev']) + len(ROWS['lss_test'])} dev/test windows")
            for p in ("dev", "test"):
                yb = Y[ROWS[f"lss_{p}"], :NB]
                print(f"bird classes scoreable on {p} soundscape windows: {int((yb.sum(0) > 0).sum())}")
            RUN["windows"] = {k: int(len(v)) for k, v in ROWS.items()}
            RUN["n_bird_classes"] = int(NB)

# ## Stage 4 · The model
# 
# ```
# 5 s audio ─► log-mel (256 mels) ─► ConvNeXt-B backbone (frozen, from AudioProtoPNet) ─► feature map [1024 × h × w]
#                                                                                            │
#           ┌────────────────────────────────────────────────────────────────────────────────┼──────────────────────┐
#           ▼                                                                                ▼                      ▼
#   bird prototypes (5 per species, initialised from AudioProtoPNet)        background prototypes (5, new)   global head (new)
#   cosine similarity at every position → best match → weighted sum                    "no bird" score         mean of map → linear
#           └──────────────────────────────► LOCAL score per species + "no bird" ◄─────┘                      GLOBAL score
# ```
# 
# * **Local score** [APN]: each prototype is compared with every position of the feature map (cosine similarity), and the best match counts. A species' score is a non-negative weighted sum of its 5 prototypes' best matches plus a bias (weights start at 1, bias at −2, as in the paper).
# * **Background prototypes** [ours]: 5 extra prototypes that together form a "no bird" output, initialised from labeled soundscape windows that contain no bird.
# * **Global head** [ours]: averages the whole feature map and applies one linear layer. This is the second, independent view.
# * Final prediction = average of the local and global probabilities.
# 
# The backbone is frozen throughout, as in the paper's prototype-training phase, so only the small heads train. With two GPUs, the backbone runs on both.
# 
# Bird species that AudioProtoPNet does not know (no matching eBird code) get prototypes initialised from feature vectors of their own training windows.
def stage_13():
    global APN_COLS, APN_HEAD, APN_IDX, APN_MAPPED, D, EVAL_ROWS, FEAT, FeatureNet, FileWindows, INIT_PROTOS, J, ModelClass, NBG, ProtoHeads, WindowItems, all_rows, amp_ctx, apn, apply_prototype_update, asl_masked, batches_by_file, best, bg_rows, clip_level, eval_scores, f, feat_net, features, i, id2label, init, k, lab2id, load_apn, make_optimizer, need, nonempty, ortho_loss, p_, partial, pick, pv, r, rng, rr, rs, s_, score_rows, slots, tr, train_heads, vecs, weighted_bce, x
    from functools import partial
    from birdclef.models.v1.prototype import ProtoHeads as ModelClass
    ProtoHeads = partial(ModelClass, n_birds=NB, n_background=CFG.n_background_prototypes, prototypes_per_class=CFG.prototypes_per_class)
    # ── Stage 4 · Model: frozen AudioProtoPNet backbone + adapted prototypes + background prototypes + global head ──
    J = CFG.prototypes_per_class
    NBG = CFG.n_background_prototypes


    def load_apn():
        """(model, id2label). Official checkpoint with its remote code [APN]; a tiny stand-in in the test harness."""
        if os.environ.get("BIRDCLEF_FAKE_APN"):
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

                def forward(self, input_values):
                    f = self.model.backbone(input_values)[0]
                    return type("O", (), {"logits": self.head(f)[0]})()
            labels = BIRD_CODES[: max(1, NB - 3)] + ["xxx1", "xxx2"]
            m = _APN(labels)
            return m, m.config.id2label
        from transformers import AutoModelForSequenceClassification
        m = AutoModelForSequenceClassification.from_pretrained(CFG.apn_model_id, trust_remote_code=True)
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




    def ortho_loss(protos):
        """[APN Eq. 4] prototypes of the same class should be orthogonal."""
        p = F.normalize(protos[: NB * J], dim=1).view(NB, J, -1)
        g = p @ p.transpose(1, 2) - torch.eye(J, device=p.device)
        return (g ** 2).sum() / (NB * J * (J - 1) / 2 + 1e-9)


    def asl_masked(logits, y, m):
        """[ASL] asymmetric loss (APN code defaults), masked; sum over classes, mean over samples."""
        xp = torch.sigmoid(logits.float())
        xn = (1 - xp + CFG.asl_clip).clamp(max=1) if CFG.asl_clip > 0 else 1 - xp
        lp = y * torch.log(xp.clamp(min=1e-8))
        ln = (1 - y) * torch.log(xn.clamp(min=1e-8))
        pt = xp * y + xn * (1 - y)
        gamma = CFG.asl_gamma_pos * y + CFG.asl_gamma_neg * (1 - y)
        loss = -(lp + ln) * (1 - pt) ** gamma
        return (loss * m).sum() / max(len(y), 1)


    def weighted_bce(logits, q, w):
        return (F.binary_cross_entropy_with_logits(logits.float(), q, reduction="none") * w).sum() / max(len(q), 1)


    # ---------------- audio loading ----------------
    class FileWindows(Dataset):
        """One item per file: (row numbers, [k, 160000] windows); a file is decoded once (or read by seeking if long)."""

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
        """Training items: (wave, row, pseudo-label slot or -1)."""

        def __init__(self, rows, slots):
            self.rows, self.slots = rows, slots

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            r = self.rows[i]
            try:
                w = read_audio(W.at[r, "path"], float(W.at[r, "start_s"]), WIN)
            except Exception as e:
                print(f"read error {W.at[r, 'path']}: {e}")
                w = np.zeros(N, np.float32)
            return torch.from_numpy(w), int(r), int(self.slots[i])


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


    @torch.no_grad()
    def features(wave):
        with amp_ctx():
            return FEAT(wave.to(DEVICE, non_blocking=True)).float()


    @torch.no_grad()
    def score_rows(heads, rows, ema_rule=None, with_apn=False):
        """Local / global probabilities for rows (in row order). With ema_rule='agreement', also accumulates the
        prototype-update evidence (idea 5): for each accepted pseudo-label, the feature vector at the spot where the
        species' best prototype matched, weighted by target x trust."""
        heads.eval()
        rows = np.asarray(rows)
        pos = {r: i for i, r in enumerate(rows)}
        pl, pg = np.zeros((len(rows), NB + 1), np.float32), np.zeros((len(rows), NB + 1), np.float32)
        apn = np.zeros((len(rows), NB), np.float32) if with_apn else None
        D = heads.protos.shape[1]
        sums = torch.zeros(NB * J + NBG, D, device=DEVICE) if ema_rule else None
        mass = torch.zeros(NB * J + NBG, device=DEVICE) if ema_rule else None
        for rr, x in batches_by_file(rows, CFG.batch_size * 2):
            feat = features(x)
            out = heads(feat)
            a_l, a_g = torch.sigmoid(out["local"]), torch.sigmoid(out["global"])
            idx = [pos[r] for r in rr]
            pl[idx], pg[idx] = a_l.cpu().numpy(), a_g.cpu().numpy()
            if with_apn:
                apn[idx] = APN_HEAD(feat)[0].float()[:, APN_COLS].cpu().numpy()
            if ema_rule:
                q = (a_l + a_g) / 2
                a = q * (1 - (a_l - a_g).abs())                                    # target x agreement
                fT = out["f"].transpose(1, 2)                                      # [B, HW, D]
                jbest = out["s_cls"].argmax(-1)                                    # [B, NB] best prototype per class
                pidx = torch.arange(NB, device=DEVICE)[None, :] * J + jbest        # [B, NB]
                where = out["arg"].gather(1, pidx)                                 # [B, NB] position of that match
                vec = fT.gather(1, where[..., None].expand(-1, -1, D))             # [B, NB, D]
                sums.index_add_(0, pidx.flatten(), (a[:, :NB, None] * vec).reshape(-1, D))
                mass.index_add_(0, pidx.flatten(), a[:, :NB].flatten())
                bgj = out["smax"][:, NB * J:].argmax(-1) + NB * J                  # best background prototype
                bwhere = out["arg"].gather(1, bgj[:, None])
                bvec = fT.gather(1, bwhere[..., None].expand(-1, -1, D))[:, 0]
                sums.index_add_(0, bgj, a[:, NB:NB + 1] * bvec)
                mass.index_add_(0, bgj, a[:, NB])
        res = {"local": pl, "global": pg, "final": (pl + pg) / 2}
        if with_apn:
            res["apn"] = apn
        if ema_rule:
            res["ema"] = (sums, mass)
        return res


    @torch.no_grad()
    def apply_prototype_update(heads, ema):
        """Idea 5: move each prototype a small step towards the mean accepted patch: p <- norm((1-eta) p + eta m)."""
        sums, mass = ema
        ok = mass >= CFG.ema_min_mass
        if ok.any():
            target = F.normalize(sums[ok] / mass[ok, None], dim=1)
            cur = F.normalize(heads.protos.data[ok], dim=1)
            heads.protos.data[ok] = F.normalize((1 - CFG.ema_eta) * cur + CFG.ema_eta * target, dim=1)
        return int(ok.sum())


    def make_optimizer(heads, train_protos, steps):
        groups = [{"params": [heads.w, heads.b, heads.w_bg, heads.b_bg, *heads.glob.parameters()], "lr": CFG.lr_heads}]
        heads.protos.requires_grad_(train_protos)
        if train_protos:
            groups.append({"params": [heads.protos], "lr": CFG.lr_prototypes})
        opt = torch.optim.AdamW(groups, weight_decay=CFG.weight_decay)
        warm = max(1, int(CFG.warmup_frac * steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(steps, 1)))))
        return opt, sched


    def train_heads(heads, tag, epochs, train_protos, pl=None):
        """Trains the heads on human-labeled rows (asymmetric loss) plus, if given, pseudo-labeled pool rows
        (BCE to the soft target, weighted by the trust rule). Checkpoint every epoch; resumes if interrupted."""
        state_path = OUT / "models" / f"{tag}_state.pt"
        done_path = OUT / "models" / f"{tag}.pt"
        if done_path.exists():
            heads.load_state_dict(torch.load(done_path, map_location=DEVICE, weights_only=True))
            print(f"{tag}: already trained, loaded")
            return
        rows = ROWS["train"]
        slots = np.full(len(rows), -1)
        if pl is not None:
            rows = np.concatenate([rows, pl["rows"]])
            slots = np.concatenate([slots, np.arange(len(pl["rows"]))])
            q_t, w_t = torch.from_numpy(pl["q"]).to(DEVICE), torch.from_numpy(pl["w"]).to(DEVICE)
        Yt, Mt = torch.from_numpy(Y).to(DEVICE), torch.from_numpy(M).to(DEVICE)
        loader = DataLoader(WindowItems(rows, slots), CFG.batch_size, shuffle=True, drop_last=True,
                            num_workers=CFG.workers, persistent_workers=CFG.workers > 0,
                            prefetch_factor=4 if CFG.workers else None)
        opt, sched = make_optimizer(heads, train_protos, epochs * len(loader))
        start = 1
        if state_path.exists():
            st = torch.load(state_path, map_location=DEVICE, weights_only=False)
            heads.load_state_dict(st["heads"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
            start = st["epoch"] + 1
            print(f"{tag}: resuming at epoch {start}")
        print(f"{tag}: {len(rows):,} windows/epoch ({0 if pl is None else len(pl['rows']):,} pseudo-labeled), "
              f"{epochs} epochs, prototypes {'trained' if train_protos else 'frozen'}")
        for ep in range(start, epochs + 1):
            heads.train()
            t0, tot, n = time.time(), 0.0, 0
            for wave, r, s in loader:
                feat = features(wave)
                out = heads(feat)
                r, s = r.to(DEVICE), s.to(DEVICE)
                h, u = s < 0, s >= 0
                loss = torch.zeros((), device=DEVICE)
                if h.any():
                    y, m = Yt[r[h]], Mt[r[h]]
                    loss = loss + asl_masked(out["local"][h], y, m) + asl_masked(out["global"][h], y, m)
                if u.any():
                    q, w = q_t[s[u]], w_t[s[u]]
                    loss = loss + CFG.pl_loss_weight * (weighted_bce(out["local"][u], q, w) +
                                                        weighted_bce(out["global"][u], q, w))
                if train_protos:
                    loss = loss + CFG.ortho_lambda * ortho_loss(heads.protos)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step(); sched.step()
                tot += loss.item(); n += 1
            print(f"  [{tag}] epoch {ep}/{epochs} loss {tot / max(n, 1):.4f} ({(time.time() - t0) / 60:.1f} min)")
            torch.save({"heads": heads.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": ep},
                       state_path)
        torch.save(heads.state_dict(), done_path)
        state_path.unlink(missing_ok=True)


    # ---------------- evaluation helpers (bird classes) ----------------
    def clip_level(scores, rows):
        f = FIDX[rows]
        order = np.argsort(f, kind="stable")
        files, start = np.unique(f[order], return_index=True)
        y = np.zeros((len(files), NB), np.int8)
        y[np.arange(len(files)), F_PRIMARY[files]] = 1
        for j, fi in enumerate(files):
            y[j, F_SECOND[fi]] = 1
        return y, np.maximum.reduceat(np.asarray(scores, np.float32)[order], start, axis=0), files


    def eval_scores(scores_of, part, cls_mask=None):
        r = ROWS[f"lss_{part}"]
        a, per = macro_auc(Y[r, :NB], scores_of(r), cls_mask)
        rf = ROWS[f"focal_{part}"]
        yc, sc, _ = clip_level(scores_of(rf), rf)
        b, perc = macro_auc(yc, sc, FOCAL_EVAL if cls_mask is None else FOCAL_EVAL & cls_mask)
        return {"soundscape_auc": a, "clip_auc": b, "per": per, "per_clip": perc}


    EVAL_ROWS = {p: np.concatenate([ROWS[f"lss_{p}"], ROWS[f"focal_{p}"]]) for p in ("dev", "test")}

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
                  f"feature map depth {D}; backbone on {max(N_GPU, 1)} device(s)")

            init = torch.randn(NB * J + NBG, D) * 0.01
            pv = apn.head.prototype_vectors.detach().float().cpu()[:, :D, 0, 0]      # [9736*J, D], class = index // J
            for k in np.flatnonzero(APN_MAPPED):
                init[k * J:(k + 1) * J] = pv[APN_IDX[k] * J:(APN_IDX[k] + 1) * J]
            # unknown birds and background: initialise from feature vectors of real training windows
            need = [k for k in range(NB) if not APN_MAPPED[k]]
            rng = np.random.default_rng(CFG.seed)
            tr = ROWS["train"]
            pick = {k: rng.permutation(tr[Y[tr, k] == 1])[:J] for k in need}
            bg_rows = tr[(Y[tr, NB] == 1) & (M[tr, NB] == 1)]
            if len(bg_rows) < NBG:   # few bird-free labeled windows: add random unlabeled windows
                bg_rows = np.concatenate([bg_rows, rng.permutation(ROWS["pool"])[: NBG - len(bg_rows)]])
            pick[-1] = rng.permutation(bg_rows)[:NBG]
            nonempty = [v for v in pick.values() if len(v)]
            all_rows = np.unique(np.concatenate(nonempty)) if nonempty else []
            if len(all_rows):
                vecs = {}
                for rr, x in batches_by_file(all_rows, CFG.batch_size):
                    f = F.normalize(features(x).flatten(2), dim=1)                     # [B, D, HW]
                    best = (f * f.mean(2, keepdim=True)).sum(1).argmax(-1)               # most typical position
                    for i, r in enumerate(rr):
                        vecs[r] = f[i, :, best[i]].cpu()
                for k, rs in pick.items():
                    slots = range(NB * J, NB * J + NBG) if k == -1 else range(k * J, (k + 1) * J)
                    for s_, r in zip(slots, rs):
                        init[s_] = vecs[r] + 0.01 * torch.randn(D)
            INIT_PROTOS = init
            print(f"prototype init: {APN_MAPPED.sum() * J} from AudioProtoPNet, {len(need) * J} for unknown birds and "
                  f"{NBG} background prototypes from data")
            RUN["apn_known_birds"] = int(APN_MAPPED.sum())

# ## Stage 5 · Step 1: adapt the prototypes to the Pantanal (ideas 2 + 3)
# 
# Train the heads on **human labels only**: bird prototypes (starting from AudioProtoPNet's), background prototypes, the class weights and the global head. The settings are the paper's prototype-training phase [APN]: frozen backbone, asymmetric loss, orthogonality loss (λ = 1.0), prototype learning rate 0.05, other parameters 5×10⁻⁴, AdamW with weight decay 10⁻⁴, cosine schedule with 5% warm-up, batch size 64.
# 
# The result is called **A0**. Every variant in Stage 7 starts from it. The table compares it on dev data with AudioProtoPNet as published (native bird outputs, on the bird classes it knows).
def stage_15():
    global A0_STATE, SCORES, e, get, heads, key, lookup, mask, name, rep, res
    # ── Stage 5 · Adapt (A0) ────────────────────────────────────────────────────────
    SCORES = {}   # (model, part) -> {"rows": rows, "final": [n, NB], ...}


    def lookup(res, rows_all):
        pos = {r: i for i, r in enumerate(rows_all)}
        return lambda rows, key="final": res[key][[pos[r] for r in rows], :NB]


    if run_stage("5_adapt"):
        with Stage("5_adapt"):
            heads = ProtoHeads(D, INIT_PROTOS).to(DEVICE)
            train_heads(heads, "A0_adapted", CFG.adapt_epochs, train_protos=True)
            torch.save(heads.state_dict(), OUT / "models" / "A0_adapted.pt")
            A0_STATE = copy.deepcopy(heads.state_dict())

            res = score_rows(heads, EVAL_ROWS["dev"], with_apn=True)
            SCORES[("A0", "dev")] = res
            get = lookup(res, EVAL_ROWS["dev"])
            rep = {}
            for name, key, mask in (("AudioProtoPNet as published", "apn", APN_MAPPED),
                                    ("A0 local head (prototypes)", "local", APN_MAPPED),
                                    ("A0 global head", "global", APN_MAPPED),
                                    ("A0 final (local+global)/2", "final", APN_MAPPED),
                                    ("A0 final, all bird classes", "final", None)):
                e = eval_scores(lambda r, k=key: get(r, k), "dev", mask)
                rep[name] = {"dev soundscape AUC": round(e["soundscape_auc"], 4), "dev focal clip AUC": round(e["clip_auc"], 4),
                             "classes": "known to APN" if mask is not None else "all birds"}
            print("Dev macro ROC-AUC on bird classes:")
            show(pd.DataFrame(rep).T)
            RUN["adapt_dev"] = rep
            save_run()

# ## Stage 6 · The cheap first test: is agreement a better guide than confidence?
# 
# Before training any student, we check the core idea on **dev windows, where the true answer is known**.
# 
# For every (window, bird species) pair, A0 gives a local probability `p_local` and a global probability `p_global`. The pseudo-label would be `q = (p_local + p_global) / 2`, and it is *correct* if `q > 0.5` matches the truth. Two ways to decide how much to trust it:
# 
# * **confidence** (standard self-labeling): `|2q − 1|`, high when q is near 0 or 1;
# * **agreement** (our idea): `1 − |p_local − p_global|`, high when the two views agree.
# 
# We measure how well each trust score **separates correct pseudo-labels from wrong ones** (ROC-AUC, where 0.5 = useless). We report it over all pairs and over the pairs that matter most: species actually present, or predicted present. If agreement beats confidence, the idea is promising; if not, that is an early, cheap negative result.
def stage_17():
    global A0_STATE, a, b, c, correct, heads, k, key, m, out, pg_, pl_, q, res, row, rows, sel, subset, t, tab, trust, verdict, y
    # ── Stage 6 · First test on dev ─────────────────────────────────────────────────
    if run_stage("6_first_test"):
        with Stage("6_first_test"):
            if ("A0", "dev") not in SCORES:
                heads = ProtoHeads(D, INIT_PROTOS).to(DEVICE)
                heads.load_state_dict(torch.load(OUT / "models" / "A0_adapted.pt", map_location=DEVICE, weights_only=True))
                A0_STATE = copy.deepcopy(heads.state_dict())
                SCORES[("A0", "dev")] = score_rows(heads, EVAL_ROWS["dev"], with_apn=True)
            res, rows = SCORES[("A0", "dev")], EVAL_ROWS["dev"]
            pl_, pg_ = res["local"][:, :NB], res["global"][:, :NB]
            q = (pl_ + pg_) / 2
            y, m = Y[rows, :NB], M[rows, :NB]
            correct = ((q > 0.5) == (y > 0.5)).astype(int)
            trust = {"confidence |2q-1|": np.abs(2 * q - 1), "agreement 1-|pL-pG|": 1 - np.abs(pl_ - pg_)}
            out = {}
            for subset, sel in (("all pairs", m > 0), ("present or predicted present", (m > 0) & ((y > 0.5) | (q > 0.5)))):
                c = correct[sel]
                row = {"pairs": int(sel.sum()), "share correct": round(float(c.mean()), 3) if len(c) else np.nan}
                for k, t in trust.items():
                    row[f"AUROC {k}"] = round(roc_auc_score(c, t[sel]), 4) if 0 < c.sum() < len(c) else np.nan
                out[subset] = row
            tab = pd.DataFrame(out).T
            print("How well does each trust score separate correct from wrong pseudo-labels? (0.5 = useless)")
            show(tab)
            key = "present or predicted present"
            a, b = tab.loc[key, "AUROC agreement 1-|pL-pG|"], tab.loc[key, "AUROC confidence |2q-1|"]
            verdict = ("not measurable on this data" if np.isnan(a) or np.isnan(b) else
                       "PROMISING: agreement separates correct labels better than confidence" if a > b else
                       "NOT CONFIRMED: confidence does at least as well as agreement here")
            print("\nFirst test:", verdict)
            RUN["first_test"] = {"table": tab.astype(str).to_dict(), "verdict": verdict}
            save_run()

# ## Stage 7 · Self-labeling: variants A, B, C, D
# 
# Each variant starts from the same A0 and runs the same number of rounds and epochs, with prototype *gradients* frozen. Only the pseudo-label rule differs:
# 
# | | each round |
# |---|---|
# | **A** | train on human labels only (control, same amount of training) |
# | **B** | score the unlabeled windows → target `q = (p_local + p_global)/2`, trust `|2q − 1|` → train on human + pseudo-labels |
# | **C** | same, but trust `1 − |p_local − p_global|` (agreement) |
# | **D** | like C, **plus** each prototype moves a step towards the sound patches it matched in trusted pseudo-labels: `p ← normalise(0.9·p + 0.1·mean accepted patch)` (idea 5) |
# 
# A pseudo-label enters the loss as soft BCE to `q`, multiplied by its trust. Nothing is thrown away by a hard threshold: low trust simply means a low weight. Human labels keep the asymmetric loss.
def stage_19():
    global A0_STATE, POOL, VARIANT_HEADS, _h, final_path, heads, n_upd, pG, pL, pl, pl_stats, q, rd, res, rtag, t0, v, w
    # ── Stage 7 · Variants ──────────────────────────────────────────────────────────
    POOL = ROWS["pool"]
    VARIANT_HEADS = {}

    if run_stage("7_variants"):
        with Stage("7_variants"):
            if "A0_STATE" not in globals():
                _h = ProtoHeads(D, INIT_PROTOS).to(DEVICE)
                _h.load_state_dict(torch.load(OUT / "models" / "A0_adapted.pt", map_location=DEVICE, weights_only=True))
                A0_STATE = copy.deepcopy(_h.state_dict())
            pl_stats = []
            for v in CFG.variants:
                final_path = OUT / "models" / f"variant_{v}.pt"
                heads = ProtoHeads(D, INIT_PROTOS).to(DEVICE)
                heads.load_state_dict(A0_STATE)
                if final_path.exists():
                    heads.load_state_dict(torch.load(final_path, map_location=DEVICE, weights_only=True))
                    VARIANT_HEADS[v] = heads
                    print(f"variant {v}: already trained, loaded")
                    continue
                seed_all(CFG.seed)
                for rd in range(1, CFG.rounds + 1):
                    rtag = f"{v}_round{rd}"
                    pl = None
                    if v != "A" and not (OUT / "models" / f"{rtag}.pt").exists():
                        t0 = time.time()
                        res = score_rows(heads, POOL, ema_rule="agreement" if v == "D" else None)
                        pL, pG = res["local"], res["global"]
                        q = (pL + pG) / 2
                        w = np.abs(2 * q - 1) if v == "B" else 1 - np.abs(pL - pG)
                        n_upd = apply_prototype_update(heads, res["ema"]) if v == "D" else 0
                        pl = {"rows": POOL, "q": q.astype(np.float32), "w": w.astype(np.float32)}
                        pl_stats.append({"variant": v, "round": rd, "windows": len(POOL),
                                         "mean bird mass / window": round(float(q[:, :NB].sum(1).mean()), 3),
                                         "share 'no bird' > 0.5": round(float((q[:, NB] > 0.5).mean()), 3),
                                         "mean trust": round(float(w.mean()), 3),
                                         "mean trust on likely birds (q>0.5)": round(float(w[:, :NB][q[:, :NB] > 0.5].mean()), 3)
                                         if (q[:, :NB] > 0.5).any() else np.nan,
                                         "prototypes updated": n_upd, "scoring min": round((time.time() - t0) / 60, 1)})
                        print(pl_stats[-1])
                    train_heads(heads, rtag, CFG.epochs_per_round, train_protos=False, pl=pl)
                torch.save(heads.state_dict(), final_path)
                VARIANT_HEADS[v] = heads
            if pl_stats:
                print("\nPseudo-label statistics per round:")
                show(pd.DataFrame(pl_stats))
                pd.DataFrame(pl_stats).to_csv(OUT / "reports" / "pseudo_label_stats.csv", index=False)
                RUN["pseudo_label_stats"] = pl_stats
            save_run()

# ## Stage 8 · Final comparison on the untouched test split (bird classes)
# 
# * **Soundscape AUC:** macro ROC-AUC over bird species with at least one positive test soundscape window (the competition's rule). The number of species is shown, because it is small.
# * **Focal clip AUC:** per held-out focal file, the maximum over its windows; macro ROC-AUC over bird species with more than 10 focal files [Y284].
# * **95% intervals:** paired bootstrap that resamples whole test *recordings* (files), never single windows, because windows from one recording are not independent [HO].
# * **AudioProtoPNet as published** is scored only on the bird species it knows; the comparisons with it use that same subset.
# 
# **How to read the paired table:** `C − B` > 0 means agreement beats confidence; this is the main claim. `D − C` > 0 means the prototype updates add value. `D − A` > 0 means the full method beats no self-labeling. When an interval contains 0, the data cannot separate the two versions.
def stage_21():
    global PAIRED, RES, S, _, a, ax, axes, b, ba, bc, boot, boots_c, boots_t, bt, col, comp, d, dc, diff, err, fast_auc_per_class, fig, files_t, heads, idx_t, ifc, it, j, ka, kb, mask, models, name, names, nclip, nm, p, pairs, per, perc, plt, pos, rankdata, res0, res_tab, rf, rng, rng_c, rows, rt, sa, sb, sc, st, title, ut, v, vals, yc, yt
    # ── Stage 8 · Test evaluation ───────────────────────────────────────────────────
    from scipy.stats import rankdata


    def fast_auc_per_class(y, s):
        y = y.astype(np.float64)
        pos = y.sum(0)
        neg = len(y) - pos
        ranks = rankdata(s, axis=0)
        auc = ((ranks * y).sum(0) - pos * (pos + 1) / 2) / np.maximum(pos * neg, 1)
        return np.where((pos > 0) & (neg > 0), auc, np.nan)


    if run_stage("8_eval"):
        with Stage("8_eval"):
            rows = EVAL_ROWS["test"]
            models = {}
            heads = ProtoHeads(D, INIT_PROTOS).to(DEVICE)
            heads.load_state_dict(torch.load(OUT / "models" / "A0_adapted.pt", map_location=DEVICE, weights_only=True))
            res0 = score_rows(heads, rows, with_apn=True)
            models["AudioProtoPNet as published"] = res0["apn"]
            models["A0 (adapted, no self-labeling)"] = res0["final"][:, :NB]
            for v in CFG.variants:
                p = OUT / "models" / f"variant_{v}.pt"
                if p.exists():
                    heads.load_state_dict(torch.load(p, map_location=DEVICE, weights_only=True))
                    models[{"A": "A (human labels only)", "B": "B (confidence)", "C": "C (agreement)",
                            "D": "D (agreement + prototype updates)"}[v]] = score_rows(heads, rows)["final"][:, :NB]
            pos = {r: i for i, r in enumerate(rows)}
            rt, rf = ROWS["lss_test"], ROWS["focal_test"]
            it, ifc = [pos[r] for r in rt], [pos[r] for r in rf]
            yt = Y[rt, :NB]
            files_t = W.loc[rt, "filename"].to_numpy()
            ut = np.unique(files_t)
            idx_t = {f: np.flatnonzero(files_t == f) for f in ut}
            rng = np.random.default_rng(CFG.seed)
            boots_t = [np.concatenate([idx_t[f] for f in rng.choice(ut, len(ut))]) for _ in range(CFG.n_boot)]

            res_tab, boot = {}, {}
            for name, S in models.items():
                mask = APN_MAPPED if name.startswith("AudioProtoPNet") else np.ones(NB, bool)
                st = S[it]
                per = np.where(mask, fast_auc_per_class(yt, st), np.nan)
                yc, sc, _ = clip_level(S[ifc], rf)
                nclip = len(yc)
                perc = np.where(mask & FOCAL_EVAL, fast_auc_per_class(yc, sc), np.nan)
                rng_c = np.random.default_rng(CFG.seed + 1)
                boots_c = [rng_c.integers(0, nclip, nclip) for _ in range(CFG.n_boot)]
                bt = np.array([np.nanmean(np.where(mask, fast_auc_per_class(yt[b], st[b]), np.nan)) for b in boots_t])
                bc = np.array([np.nanmean(np.where(mask & FOCAL_EVAL, fast_auc_per_class(yc[b], sc[b]), np.nan)) for b in boots_c])
                boot[name] = (bt, bc)
                res_tab[name] = {"soundscape AUC": np.nanmean(per), "species (soundscape)": int(np.isfinite(per).sum()),
                                 "soundscape 95%": f"[{np.nanpercentile(bt, 2.5):.3f}, {np.nanpercentile(bt, 97.5):.3f}]",
                                 "focal clip AUC": np.nanmean(perc), "species (focal)": int(np.isfinite(perc).sum()),
                                 "focal 95%": f"[{np.nanpercentile(bc, 2.5):.3f}, {np.nanpercentile(bc, 97.5):.3f}]"}
            RES = pd.DataFrame(res_tab).T
            print("TEST, bird classes (macro ROC-AUC):")
            show(RES.round(4))
            RES.to_csv(OUT / "reports" / "test_results.csv")

            names = list(models)
            nm = {k.split(" ")[0]: k for k in names}
            pairs = [("B", "A"), ("C", "B"), ("D", "C"), ("D", "A"), ("A0", "AudioProtoPNet"), ("D", "AudioProtoPNet")]
            comp = []
            for a, b in pairs:
                if a in nm and b in nm:
                    ka, kb = nm[a], nm[b]
                    if b == "AudioProtoPNet":   # compare on the species AudioProtoPNet knows
                        sa = models[ka][it]
                        sb = models[kb][it]
                        ba = np.array([np.nanmean(np.where(APN_MAPPED, fast_auc_per_class(yt[x], sa[x]), np.nan)) for x in boots_t])
                        d = ba - boot[kb][0]
                        diff = float(np.nanmean(np.where(APN_MAPPED, fast_auc_per_class(yt, sa), np.nan)) - RES.loc[kb, "soundscape AUC"])
                    else:
                        d = boot[ka][0] - boot[kb][0]
                        diff = float(RES.loc[ka, "soundscape AUC"] - RES.loc[kb, "soundscape AUC"])
                    dc = boot[ka][1] - boot[kb][1] if b != "AudioProtoPNet" else None
                    comp.append({"comparison": f"{ka}  minus  {kb}", "soundscape diff": round(diff, 4),
                                 "soundscape 95%": f"[{np.nanpercentile(d, 2.5):+.4f}, {np.nanpercentile(d, 97.5):+.4f}]",
                                 "share > 0": f"{np.nanmean(d > 0):.0%}",
                                 "focal clip diff": round(float(RES.loc[ka, "focal clip AUC"] - RES.loc[kb, "focal clip AUC"]), 4)
                                 if dc is not None else "n/a",
                                 "focal 95%": f"[{np.nanpercentile(dc, 2.5):+.4f}, {np.nanpercentile(dc, 97.5):+.4f}]"
                                 if dc is not None else "n/a"})
            PAIRED = pd.DataFrame(comp)
            print("\nPaired bootstrap (resampling whole test recordings):")
            show(PAIRED)
            PAIRED.to_csv(OUT / "reports" / "test_paired.csv", index=False)

            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(12, 0.5 * len(names) + 1.2), sharey=True)
            for ax, col, j, title in ((axes[0], "soundscape AUC", 0, "test soundscape windows"),
                                      (axes[1], "focal clip AUC", 1, "test focal clips")):
                vals = RES[col].astype(float).to_numpy()
                err = np.array([[v - np.nanpercentile(boot[n][j], 2.5), np.nanpercentile(boot[n][j], 97.5) - v]
                                for n, v in zip(names, vals)]).T
                ax.barh(range(len(names)), vals, xerr=np.clip(err, 0, None),
                        color=["#b4b2a9" if n.startswith(("Audio", "A0", "A ")) else "#7f77dd" for n in names])
                ax.set_title(title); ax.set_xlim(max(0.4, np.nanmin(vals) - 0.1), 1.0)
            axes[0].set_yticks(range(len(names))); axes[0].set_yticklabels(names); axes[0].invert_yaxis()
            fig.supxlabel("macro ROC-AUC over bird species (bars: 95% bootstrap interval)")
            plt.tight_layout(); plt.savefig(OUT / "reports" / "test_results.png", dpi=110); plt.close()
            RUN["test_results"] = RES.round(4).astype(str).to_dict()
            RUN["test_paired"] = PAIRED.astype(str).to_dict("records")
            save_run()

# ## Summary
# 
# The cell below prints the main results in one table, plus the time and GPU memory used by each stage. Everything is also saved in `reports/run_record.json`, `reports/test_results.csv` and `reports/test_paired.csv`.
# 
# **What to tell your mentor**
# 1. The first test (Stage 6): does agreement separate correct pseudo-labels from wrong ones better than confidence does?
# 2. `C − B` on test, with its interval: the main claim.
# 3. `D − C`: does updating the prototypes add value?
# 4. `A0` vs AudioProtoPNet as published: how much adapting to the Pantanal gives by itself.
# 
# Report the number of species behind each score, and that this is a birds-only evaluation (not comparable with the leaderboard).
def stage_23():
    # ── Summary ─────────────────────────────────────────────────────────────────────
    print("First test (dev):", RUN.get("first_test", {}).get("verdict", "not run"))
    if "RES" in globals():
        print("\nTest results (bird classes):")
        show(RES[["soundscape AUC", "species (soundscape)", "soundscape 95%", "focal clip AUC", "focal 95%"]].round(4))
    if "PAIRED" in globals() and len(PAIRED):
        print("\nPaired comparisons:")
        show(PAIRED[["comparison", "soundscape diff", "soundscape 95%", "share > 0", "focal clip diff", "focal 95%"]])
    print("\nminutes per stage:", {k: round(v / 60, 1) for k, v in RUN["stage_seconds"].items()})
    print("peak GPU GB:", RUN.get("peak_gpu_gb"))
    print(f"\nOutputs: {OUT}")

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
