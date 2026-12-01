"""Notebook-derived workflow. Models live in models/; stages retain original execution order.
See docs/implementation.md for provenance and runtime limitations.
"""

# ## Sources
# 
# | Tag | Source | Used for |
# |---|---|---|
# | **[APN]** | Heinrich, Sick & Scholz, *AudioProtoPNet*, arXiv:2404.10420; checkpoint `DBD-research-group/AudioProtoPNet-5-BirdSet-XCL` | Frozen backbone, log-mel settings, published outputs |
# | **[PERCH]** | van Merriënboer et al., *Perch 2.0*, arXiv:2508.04665; Kaggle model `google/bird-vocalization-classifier` (perch_v2) | Frozen 1,536-dim embedding and 14,795-class outputs per 5 s window at 32 kHz |
# | **[P26]** | Miyaguchi, Gustineli & Cheung, *Can Tokens Compete?*, arXiv:2607.14474 | Frozen Perch + probe; species mapping by scientific name; mean-embedding prototypes (positive − negative cosine); focal kNN accuracy over recording centroids, k = 10 (Perch 0.71, BirdNET 0.58, 206 species) |
# 
# **Our own choices:**
# - The linear probe: logistic, AdamW, 30 epochs.
# - How the kNN details the paper leaves open are filled in: leave-one-out, cosine similarity, majority vote, centroids from the windows we extract.
# - The focal split rule.
# - The Xeno-canto / iNaturalist breakdown.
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

    @dataclass
    class Config:
        # ---------------- run control ----------------
        run_name: str = "focal_v3a"
        seed: int = 42
        pilot: bool = True            # True = small end-to-end check (~20-30 min). Set False for the real run.
        stop_after: str = ""          # "" = run everything; or a stage name, e.g. "5_perch"
        resume_from: str = ""         # folder of a previous run's output (attached as input), to continue from it

        # ---------------- audio / windows ----------------
        sr: int = 32000
        win_s: int = 5
        focal_test_frac: float = 0.10        # share of each species' recordings held out
        train_windows_per_file: int = 2      # spread evenly over the recording
        test_windows_per_file: int = 6       # clip score = max over windows

        # ---------------- AudioProtoPNet  [APN] ----------------
        apn_model_id: str = "DBD-research-group/AudioProtoPNet-5-BirdSet-XCL"
        apn_n_fft: int = 2048
        apn_hop: int = 256
        apn_n_mels: int = 256
        apn_top_db: float = 80.0
        apn_mean: float = -13.369
        apn_std: float = 13.162
        apn_batch: int = 64

        # ---------------- Perch v2  [PERCH] ----------------
        perch_backend: str = "auto"          # auto | tf | onnx
        perch_kaggle_gpu: str = "google/bird-vocalization-classifier/tensorFlow2/perch_v2"
        perch_kaggle_cpu: str = "google/bird-vocalization-classifier/tensorFlow2/perch_v2_cpu"
        perch_onnx_repo: str = "justinchuby/Perch-onnx"
        perch_onnx_file: str = "perch_v2_no_dft.onnx"
        perch_batch: int = 64

        # ---------------- heads (fitted on focal training windows) ----------------
        probe_epochs: int = 30
        probe_lr: float = 1e-3
        probe_wd: float = 1e-4
        probe_batch: int = 1024
        knn_k: int = 10                      # [P26]

        # ---------------- evaluation ----------------
        n_boot: int = 1000
        workers: int = 4


    CFG = Config()
    if os.environ.get("BIRDCLEF_CFG"):
        CFG = replace(CFG, **json.loads(os.environ["BIRDCLEF_CFG"]))
    if TEST_MODE:
        CFG = replace(CFG, pilot=True, workers=0, apn_batch=8, perch_batch=8, probe_epochs=5, n_boot=50,
                      test_windows_per_file=2)
    elif CFG.pilot:
        CFG = replace(CFG, n_boot=200)
    if os.environ.get("BIRDCLEF_CFG"):
        CFG = replace(CFG, **json.loads(os.environ["BIRDCLEF_CFG"]))
    PILOT_FOCAL_PER_CLASS = 6 if CFG.pilot else None
    print(json.dumps(asdict(CFG), indent=1))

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
    OUT = Path(os.environ.get("BIRDCLEF_OUT", "/kaggle/working/focal_v3a" if ON_KAGGLE else "focal_v3a"))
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


    STAGE_ORDER = ["1_metadata", "2_split", "3_windows", "4_apn", "5_perch", "6_heads", "7_eval"]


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
    global SPLIT, clean_outputs_if_mismatch, focal_split, focal_used, fu, idx, keep, lab, n_bird, n_sp, p, part, rng, source_of, split_path, tab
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
            clean_outputs_if_mismatch(split_path, lambda old: old.get("pilot") == CFG.pilot)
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

# ## Stages 4–5 · Frozen models: embeddings and published outputs
# 
# For every window, each frozen model gives:
# - an **embedding**: AudioProtoPNet's mean-pooled 1,024-number feature map, or Perch's 1,536-number embedding;
# - its **published outputs** for our species.
# 
# Our species are matched to AudioProtoPNet by **eBird code**, and to Perch by **scientific name**, as in [P26]. Both stages print which birds each model doesn't know.
# 
# Results are saved every few minutes, so an interrupted run continues where it stopped.
def stage_12():
    global APN_ARR, APN_COLS, APN_IDX, APN_KNOWS, D_APN, FEAT, FP32_REDO, FeatureNet, FileWindows, amp_ctx, apn, apn_features, apn_fn, feat_net, id2label, lab2id, load_apn, p_, run_extraction, test_set
    # ── Stage 4 · AudioProtoPNet: frozen embeddings (all windows) and published outputs (test windows) ──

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


    def run_extraction(name, rows, model_fn, dims, batch, save_every_s=180):
        """Runs model_fn over windows `rows`; each output k is stored in OUT/cache/{name}_{k}.npy (float16).
        Progress is saved every few minutes, so an interrupted run continues where it stopped."""
        arrays = {k: open_memmap(f"{name}_{k}", (NW, d)) for k, d in dims.items()}
        done, done_path = done_mask(name, NW)
        rows = np.asarray(rows)
        todo = rows[~done[rows]]
        print(f"{name}: {len(todo):,} of {len(rows):,} windows to compute")
        if len(todo) == 0:
            return arrays
        loader = DataLoader(FileWindows(todo), batch_size=None, shuffle=False, num_workers=CFG.workers,
                            prefetch_factor=4 if CFG.workers else None)
        bx, br = [], []
        t0 = last = time.time()
        n_done = 0

        def flush():
            nonlocal bx, br, n_done
            if not bx:
                return
            x, r = np.concatenate(bx), np.concatenate(br)
            for i in range(0, len(x), batch):
                out = model_fn(x[i:i + batch])
                for k in arrays:
                    arrays[k][r[i:i + batch]] = np.asarray(out[k], np.float32).astype(np.float16)
            done[r] = True
            n_done += len(r)
            bx, br = [], []

        for rr, w in loader:
            bx.append(np.asarray(w, np.float32)); br.append(np.asarray(rr))
            if sum(len(b) for b in br) >= batch * 4:
                flush()
            if time.time() - last > save_every_s:
                for a in arrays.values():
                    a.flush()
                np.save(done_path, done)
                last = time.time()
                rate = n_done / (last - t0)
                print(f"  {n_done:,}/{len(todo):,} windows, {rate:.0f}/s, ~{(len(todo) - n_done) / max(rate, 1e-6) / 60:.0f} min left")
        flush()
        for a in arrays.values():
            a.flush()
        np.save(done_path, done)
        print(f"{name}: done in {(time.time() - t0) / 60:.1f} min")
        return arrays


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




    def amp_ctx():
        return torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda")


    FP32_REDO = {"windows": 0}


    @torch.no_grad()
    def apn_features(wave):
        """Backbone feature map in fp16; windows whose fp16 result overflows are recomputed in fp32."""
        wave = torch.nan_to_num(wave.to(DEVICE, non_blocking=True))
        with amp_ctx():
            f = FEAT(wave).float()
        bad = ~torch.isfinite(f).flatten(1).all(1)
        if bad.any():
            f[bad] = FEAT(wave[bad]).float()
            FP32_REDO["windows"] += int(bad.sum())
        return f


    if run_stage("4_apn"):
        with Stage("4_apn"):
            seed_all(CFG.seed)
            apn, id2label = load_apn()
            apn = apn.to(DEVICE).eval()
            for p_ in apn.parameters():
                p_.requires_grad_(False)
            lab2id = {v.lower(): k for k, v in id2label.items()}
            APN_IDX = np.array([lab2id.get(c.lower(), -1) for c in CLASSES])      # our class -> APN class (eBird code)
            APN_KNOWS = APN_IDX >= 0
            APN_COLS = torch.from_numpy(np.where(APN_KNOWS, APN_IDX, 0)).to(DEVICE)
            feat_net = FeatureNet(apn.model.backbone).to(DEVICE).eval()
            FEAT = nn.DataParallel(feat_net) if N_GPU > 1 else feat_net
            D_APN = int(apn_features(torch.zeros(1, N)).shape[1])
            print(f"AudioProtoPNet knows {APN_KNOWS[IS_BIRD].sum()} of {IS_BIRD.sum()} birds "
                  f"({APN_KNOWS.sum()} of {C} classes) by eBird code; embedding size {D_APN}")
            print("  birds it does not know:", ", ".join(f"{CLASSES[i]} ({NAME[i]})"
                                                        for i in np.flatnonzero(IS_BIRD & ~APN_KNOWS)) or "none")
            test_set = set(ROWS["test"].tolist())

            @torch.no_grad()
            def apn_fn(x):
                f = apn_features(torch.from_numpy(x))
                emb = f.mean((2, 3)).cpu().numpy()                                 # mean-pooled embedding
                pub = np.zeros((len(x), C), np.float32)
                # the published head scores ~48,700 prototypes: run it in chunks of 8 windows to fit in GPU memory
                out = [torch.sigmoid(apn.head(f[i:i + 8])[0].float())[:, APN_COLS].cpu() for i in range(0, len(f), 8)]
                pub[:] = torch.cat(out).numpy() * APN_KNOWS[None]
                return {"emb": emb, "pub": pub}

            # embeddings for all windows; the published head is cheap enough to run on all of them too
            APN_ARR = run_extraction("apn", np.arange(NW), apn_fn, {"emb": D_APN, "pub": C}, CFG.apn_batch)
            print("windows recomputed in fp32 after fp16 overflow:", FP32_REDO["windows"])
            RUN["apn_known_birds"] = int(APN_KNOWS[IS_BIRD].sum())
            del apn, FEAT, feat_net
            gc.collect(); torch.cuda.empty_cache()

def stage_13():
    global EMB_KEY, LAB_KEY, N_LAB, PERCH_ARR, PERCH_IDX, PERCH_KNOWS, PERCH_RUN, _kaggle_model_dir, _labels_csv, _norm_name, _ort_gpu_ok, _pick_outputs, backend_fake, backend_onnx, backend_tf, cols, desc, dt, importlib_util, make, mdir, n_rows, name, order, perch_class_index, perch_fn, run, subprocess, t0, test, xb
    # ── Stage 5 · Perch v2: frozen embeddings and published outputs ─────────────────
    # Perch v2 is a TensorFlow model. Kaggle images change, so several ways to run it are tried in order and the first
    # that really works (checked on a test batch) is used:
    #   1. TensorFlow on the GPU       (Kaggle model .../perch_v2)
    #   2. onnxruntime on the GPU      (ONNX conversion justinchuby/Perch-onnx; onnxruntime-gpu is installed if needed)
    #   3. TensorFlow or onnxruntime on the CPU (works, but slow: the stage prints the expected time)
    import importlib.util as importlib_util
    import subprocess

    def _norm_name(x):
        return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", "", str(x).replace("_", " ").lower())).strip()


    def perch_class_index(labels_path, n_expected=None):
        """Our class -> Perch output column, by scientific name [P26]. Tries every column, with and without header."""
        p = Path(labels_path)
        tables = [("header", pd.read_csv(p)), ("no header", pd.read_csv(p, header=None))]
        ours = [_norm_name(s) for s in SCI]
        best = None
        for kind, t in tables:
            for col in t.columns:
                names = [_norm_name(v) for v in t[col].tolist()]
                index = {}
                for i, n in enumerate(names):
                    index.setdefault(n, i)
                idx = np.array([index.get(s, -1) if s else -1 for s in ours])
                key = (int((idx >= 0).sum()), len(names) == n_expected)
                if best is None or key > best[0]:
                    best = (key, idx, len(names), f"{kind}, column {col!r}")
        (score, _), idx, n_rows, how = best
        print(f"Perch labels: {p.name}, {n_rows} rows, matched {score} of {C} classes using {how}")
        return idx, n_rows


    def _kaggle_model_dir(handle):
        """Attached Kaggle model first (Add Input -> Models), else download it with kagglehub (needs Internet on)."""
        tag = handle.rstrip("/").split("/")[-1]
        hits = [h for h in glob.glob("/kaggle/input/**/saved_model.pb", recursive=True) if f"/{tag}/" in h + "/"]
        if hits:
            return Path(hits[0]).parent
        import kagglehub
        return Path(kagglehub.model_download(handle))


    def _labels_csv(model_dir, n_labels):
        cands = sorted(glob.glob(str(Path(model_dir) / "**" / "*.csv"), recursive=True))
        if not cands:
            raise FileNotFoundError(f"no labels .csv in {model_dir}")
        # the right file has one row per Perch output (allow a header row)
        for c in cands:
            n = sum(1 for _ in open(c))
            if n in (n_labels, n_labels + 1):
                return c
        return cands[0]


    def _pick_outputs(outs):
        two_d = {k: v.shape for k, v in outs.items() if np.ndim(v) == 2}
        emb = next((k for k in two_d if "embedding" in k.lower() and "spatial" not in k.lower() and two_d[k][1] == 1536),
                   next((k for k in two_d if two_d[k][1] == 1536), None))
        lab = next((k for k in two_d if k.lower() in ("label", "labels", "logits") and k != emb), None)
        if lab is None:
            rest = [k for k in two_d if k != emb]
            lab = max(rest, key=lambda k: two_d[k][1]) if rest else None
        if emb is None or lab is None:
            raise RuntimeError(f"cannot identify Perch outputs: {two_d}")
        return emb, lab, int(two_d[lab][1])


    def backend_tf(gpu):
        import tensorflow as tf
        for g in tf.config.list_physical_devices("GPU"):
            try:
                tf.config.experimental.set_memory_growth(g, True)    # leave GPU memory for PyTorch
            except Exception:
                pass
        if gpu and not tf.config.list_physical_devices("GPU"):
            raise RuntimeError(f"TensorFlow {tf.__version__} sees no GPU")
        mdir = _kaggle_model_dir(CFG.perch_kaggle_gpu if gpu else CFG.perch_kaggle_cpu)
        model = tf.saved_model.load(str(mdir))
        sig = model.signatures["serving_default"]
        in_name = list(sig.structured_input_signature[1].keys())[0]

        def run(x):
            return {k: v.numpy() for k, v in sig(**{in_name: tf.constant(np.asarray(x, np.float32))}).items()}
        return run, mdir, f"TensorFlow {tf.__version__} on {'GPU' if gpu else 'CPU'}"


    def _ort_gpu_ok():
        try:
            import onnxruntime as ort
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass
            return "CUDAExecutionProvider" in ort.get_available_providers()
        except Exception:
            return False


    def backend_onnx(gpu):
        if importlib_util.find_spec("onnxruntime") is None or (gpu and not _ort_gpu_ok()):
            cuda_major = int((torch.version.cuda or "12").split(".")[0])
            spec = ("onnxruntime-gpu>=1.27" if cuda_major >= 13 else "onnxruntime-gpu>=1.19,<1.27") if gpu else "onnxruntime"
            subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "-q", "onnxruntime", "onnxruntime-gpu"],
                           capture_output=True)
            print("installing", spec)
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec], capture_output=True)
        import onnxruntime as ort
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:
                pass
        hits = sorted(glob.glob("/kaggle/input/**/perch_v2*.onnx", recursive=True))
        if hits:
            path = hits[0]
        else:
            from huggingface_hub import hf_hub_download
            path = hf_hub_download(CFG.perch_onnx_repo, CFG.perch_onnx_file, local_dir=str(OUT / "cache"))
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if gpu else ["CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = os.cpu_count()
        sess = ort.InferenceSession(str(path), so, providers=[p for p in prov if p in ort.get_available_providers()])
        if gpu and sess.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"onnxruntime runs on {sess.get_providers()}, not the GPU")
        inp = sess.get_inputs()[0]
        fixed = inp.shape[0] if isinstance(inp.shape[0], int) and inp.shape[0] > 0 else None
        names = [o.name for o in sess.get_outputs()]

        def run(x):
            x = np.ascontiguousarray(x, np.float32)
            if fixed is None:
                return dict(zip(names, sess.run(None, {inp.name: x})))
            parts = []
            for i in range(0, len(x), fixed):
                xb = x[i:i + fixed]
                pad = fixed - len(xb)
                o = sess.run(None, {inp.name: np.pad(xb, ((0, pad), (0, 0))) if pad else xb})
                parts.append([a[:len(a) - pad] if pad else a for a in o])
            return {n: np.concatenate([p[j] for p in parts]) for j, n in enumerate(names)}
        # labels come with the Kaggle model (same class order as the ONNX conversion)
        mdir = _kaggle_model_dir(CFG.perch_kaggle_cpu)
        return run, mdir, f"onnxruntime {ort.__version__} on {sess.get_providers()[0]}"


    def backend_fake():
        """Synthetic test harness only: a fixed random projection of the log spectrum."""
        rng = np.random.default_rng(0)
        proj = rng.standard_normal((257, 1536)).astype(np.float32)
        lab_names = list(SCI[: max(1, C - 2)]) + ["Fake species one", "Fake species two"]
        mdir = OUT / "cache" / "fake_perch"
        mdir.mkdir(exist_ok=True)
        pd.DataFrame({"scientific_name": lab_names}).to_csv(mdir / "labels.csv", index=False)
        head = rng.standard_normal((1536, len(lab_names))).astype(np.float32) / 40

        def run(x):
            x = np.asarray(x, np.float32); x = x[:, : x.shape[1] // 512 * 512]
            spec = np.abs(np.fft.rfft(x.reshape(len(x), -1, 512), axis=2)).mean(1)
            e = np.log1p(spec) @ proj
            return {"embedding": e, "label": e @ head}
        return run, mdir, "fake (test harness)"


    if run_stage("5_perch"):
        with Stage("5_perch"):
            if os.environ.get("BIRDCLEF_FAKE_PERCH"):
                order = [("fake", backend_fake)]
            else:
                order = {"auto": [("TF GPU", lambda: backend_tf(True)), ("ONNX GPU", lambda: backend_onnx(True)),
                                  ("TF CPU", lambda: backend_tf(False)), ("ONNX CPU", lambda: backend_onnx(False))],
                         "tf": [("TF GPU", lambda: backend_tf(True)), ("TF CPU", lambda: backend_tf(False))],
                         "onnx": [("ONNX GPU", lambda: backend_onnx(True)), ("ONNX CPU", lambda: backend_onnx(False))]
                         }[CFG.perch_backend]
            PERCH_RUN = None
            for name, make in order:
                try:
                    run, mdir, desc = make()
                    test = run(np.random.default_rng(0).standard_normal((2, N)).astype(np.float32) * 0.01)
                    EMB_KEY, LAB_KEY, N_LAB = _pick_outputs(test)
                    xb = np.random.default_rng(1).standard_normal((CFG.perch_batch, N)).astype(np.float32) * 0.01
                    t0 = time.time(); run(xb); dt = time.time() - t0
                    PERCH_RUN = run
                    print(f"Perch backend: {desc} | outputs: embedding '{EMB_KEY}', labels '{LAB_KEY}' ({N_LAB} classes)"
                          f" | {CFG.perch_batch / dt:.0f} windows/s -> about {NW / (CFG.perch_batch / dt) / 60:.0f} min "
                          f"for {NW:,} windows")
                    RUN["perch_backend"] = desc
                    break
                except Exception as e:
                    print(f"Perch backend '{name}' not usable: {type(e).__name__}: {str(e)[:200]}")
            if PERCH_RUN is None:
                raise RuntimeError("No way to run Perch v2 worked. Send the messages above.")
            if "CPU" in RUN["perch_backend"] and not TEST_MODE:
                print("WARNING: Perch is running on the CPU. Check the time estimate above; if it is many hours, stop "
                      "the run and send me the messages above.")
            PERCH_IDX, n_rows = perch_class_index(_labels_csv(mdir, N_LAB), N_LAB)
            if n_rows not in (N_LAB, N_LAB + 1):
                print(f"WARNING: the labels file has {n_rows} rows but Perch has {N_LAB} outputs.")
            PERCH_KNOWS = PERCH_IDX >= 0
            print(f"Perch knows {PERCH_KNOWS[IS_BIRD].sum()} of {IS_BIRD.sum()} birds ({PERCH_KNOWS.sum()} of {C} classes) "
                  f"by scientific name")
            print("  birds it does not know:", ", ".join(f"{CLASSES[i]} ({NAME[i]})"
                                                        for i in np.flatnonzero(IS_BIRD & ~PERCH_KNOWS)) or "none")
            cols = np.flatnonzero(PERCH_KNOWS)

            def perch_fn(x):
                o = PERCH_RUN(x)
                pub = np.full((len(x), C), -30.0, np.float32)                       # unknown classes: very low logit
                pub[:, cols] = o[LAB_KEY][:, PERCH_IDX[cols]]
                return {"emb": o[EMB_KEY], "pub": pub}

            PERCH_ARR = run_extraction("perch", np.arange(NW), perch_fn, {"emb": 1536, "pub": C}, CFG.perch_batch)
            RUN["perch_known_birds"] = int(PERCH_KNOWS[IS_BIRD].sum())

# ## Stage 6 · Simple heads on the frozen embeddings
# 
# All heads are fitted only on the **focal training windows**:
# - **Linear probe:** a logistic classifier on the standardised embedding.
# - **Mean prototypes** [P26]: for each species, a positive prototype (the mean embedding of its windows) and a negative one (the mean of all other windows). The score is the cosine similarity to the positive minus the cosine similarity to the negative.
# - **kNN accuracy** [P26]: each recording is one point (the mean of its window embeddings). We look up its 10 nearest recordings, leaving the recording itself out, and check whether the most common species among them is the right one.
def stage_15():
    global E, KNN, SCORES, a_, arr, k_, knn_accuracy, linear_probe, load_emb, mean_prototypes, model
    # ── Stage 6 · Heads on the frozen embeddings: linear probe, mean prototypes, kNN ──

    def load_emb(arr):
        return np.nan_to_num(np.asarray(arr["emb"], np.float32))


    def linear_probe(E, name):
        """Logistic linear classifier on standardised embeddings; BCE with secondary species masked."""
        path = OUT / "models" / f"probe_{name}.pt"
        tr, te = ROWS["train"], ROWS["test"]
        mu, sd = E[tr].mean(0), E[tr].std(0) + 1e-6
        Xtr = torch.from_numpy((E[tr] - mu) / sd).to(DEVICE)
        Xte = torch.from_numpy((E[te] - mu) / sd).to(DEVICE)
        Ytr, Mtr = torch.from_numpy(Y[tr]).to(DEVICE), torch.from_numpy(M[tr]).to(DEVICE)
        lin = nn.Linear(E.shape[1], C).to(DEVICE)
        if path.exists():
            lin.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
        else:
            g = torch.Generator(device="cpu").manual_seed(CFG.seed)
            opt = torch.optim.AdamW(lin.parameters(), lr=CFG.probe_lr, weight_decay=CFG.probe_wd)
            steps = CFG.probe_epochs * math.ceil(len(tr) / CFG.probe_batch)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
            for ep in range(CFG.probe_epochs):
                perm = torch.randperm(len(tr), generator=g).to(DEVICE)
                for i in range(0, len(tr), CFG.probe_batch):
                    b = perm[i:i + CFG.probe_batch]
                    loss = (F.binary_cross_entropy_with_logits(lin(Xtr[b]), Ytr[b], reduction="none") * Mtr[b]).sum(1).mean()
                    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            torch.save(lin.state_dict(), path)
        with torch.no_grad():
            return torch.sigmoid(lin(Xte)).cpu().numpy()


    def mean_prototypes(E):
        """[P26] per species: positive prototype = mean embedding of its training windows, negative = mean of all
        other training windows; score = cos(x, positive) - cos(x, negative)."""
        tr, te = ROWS["train"], ROWS["test"]
        Z = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
        yp = Y[tr]                                              # primary labels of training windows
        n_c = yp.sum(0)
        s_c = yp.T @ Z[tr]                                      # [C, D]
        pos = s_c / np.maximum(n_c[:, None], 1)
        neg = (Z[tr].sum(0, keepdims=True) - s_c) / np.maximum(len(tr) - n_c[:, None], 1)
        pos /= np.linalg.norm(pos, axis=1, keepdims=True) + 1e-8
        neg /= np.linalg.norm(neg, axis=1, keepdims=True) + 1e-8
        sc = Z[te] @ pos.T - Z[te] @ neg.T
        sc[:, n_c == 0] = -2.0                                  # no training data -> can never be chosen
        return sc.astype(np.float32)


    @torch.no_grad()
    def knn_accuracy(E, k):
        """[P26] kNN accuracy over recording centroids: one point per recording (mean of its normalised window
        embeddings), leave-one-out, cosine similarity, majority vote of the k nearest recordings (ties broken by summed
        similarity). Returns per-species accuracy over species with >= 2 recordings."""
        Z = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-8)
        files = np.unique(FIDX)
        cent = np.zeros((len(files), E.shape[1]), np.float32)
        np.add.at(cent, np.searchsorted(files, FIDX), Z)
        cent /= np.linalg.norm(cent, axis=1, keepdims=True) + 1e-8
        lab = F_PRIMARY[files]
        X = torch.from_numpy(cent).to(DEVICE)
        L = torch.from_numpy(lab).to(DEVICE)
        pred = np.zeros(len(files), np.int64)
        for i in range(0, len(files), 2048):
            s = X[i:i + 2048] @ X.T
            s[torch.arange(len(s)), torch.arange(i, i + len(s), device=DEVICE)] = -9          # leave one out
            val, idx = s.topk(k, dim=1)
            votes = torch.zeros(len(s), C, device=DEVICE)
            votes.scatter_add_(1, L[idx], torch.ones_like(val))
            votes += 1e-3 * torch.zeros(len(s), C, device=DEVICE).scatter_add_(1, L[idx], val)   # tie-break
            pred[i:i + len(s)] = votes.argmax(1).cpu().numpy()
        n_per = np.bincount(lab, minlength=C)
        ok = n_per >= 2
        acc = np.full(C, np.nan)
        hit = np.bincount(lab, weights=(pred == lab).astype(float), minlength=C)
        acc[ok] = hit[ok] / n_per[ok]
        return acc


    if run_stage("6_heads"):
        with Stage("6_heads"):
            seed_all(CFG.seed)
            SCORES, KNN = {}, {}
            for model, arr in (("AudioProtoPNet", APN_ARR), ("Perch v2", PERCH_ARR)):
                E = load_emb(arr)
                SCORES[f"{model} as published"] = np.asarray(arr["pub"], np.float32)[ROWS["test"]]
                SCORES[f"{model} + linear probe"] = linear_probe(E, model.split()[0].lower())
                SCORES[f"{model} mean prototypes"] = mean_prototypes(E)
                print(f"{model}: scores prepared for ROC-AUC evaluation")
            np.savez(OUT / "reports" / "test_scores.npz", rows=ROWS["test"], n_windows=NW,
                     test_files=W["filename"].to_numpy()[ROWS["test"]].astype(str), classes=np.array(CLASSES),
                     apn_knows=APN_KNOWS, perch_knows=PERCH_KNOWS,
                     **{"score__" + k: v for k, v in SCORES.items()})

# ## Stage 7 · Results: the numbers to beat
# 
# **Main comparison:** the birds **both** models know, so every model is scored on exactly the same species.
# - **Clip AUC:** a clip's score is the maximum over its windows.
# - **Window AUC.**
# - **Top-1 accuracy:** is the highest-scoring species the right one? Balanced, so every species counts equally.
# - **Breakdown by source:** Xeno-canto vs iNaturalist clips. Both models were trained on Xeno-canto, so Xeno-canto clips may have been in their training data.
# 
# **Paired comparisons** are against **Perch v2 + linear probe**, the strongest expected baseline. A difference counts as real when its 95% interval excludes 0.
def stage_17():
    global RES
    from birdclef.evaluation.focal import evaluate_baselines
    if run_stage("7_eval"):
        with Stage("7_eval"):
            RES = evaluate_baselines(globals())
            save_run()

# ## Summary
# 
# The two tables to send are:
# - the **RESULTS** table (the numbers to beat);
# - the **kNN** table (does our Perch kNN match the paper's 0.71?).
# 
# In step 2, every new prototype idea is compared against these numbers.
def stage_19():
    print("ROC-AUC baseline reports:", OUT / "reports")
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
