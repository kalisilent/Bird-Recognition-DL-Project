"""Command-line entry point. Run --help without installing model dependencies."""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def prepare_run(out, identity):
    """Reject incompatible reuse instead of deleting cached experiments."""
    out = Path(out)
    marker = out / "repository_run.json"
    if marker.exists():
        if json.loads(marker.read_text()) != identity:
            raise ValueError("Output contains a different configuration. Choose a new --output directory.")
    elif out.exists() and any(out.iterdir()):
        raise ValueError("Output is nonempty and has no repository run record. Choose a new --output directory.")
    out.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(identity, indent=2), encoding="utf-8")


def main():
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description="BirdCLEF research: EDA, v1 self-labeling, v2 ablations, v3 SE/slots")
    parser.add_argument("command", choices=["eda", "train", "baselines"])
    parser.add_argument("--version", choices=["v1", "v2", "v3"], default="v3")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--data", type=Path, required=True, help="Competition directory containing train.csv")
    parser.add_argument("--output", type=Path, help="Dedicated run directory (never automatically erased)")
    parser.add_argument("--variant", help="v1: A/B/C/D; v2: V0-V6; v3: V0/SE/BGS/SLOT")
    parser.add_argument("--pilot", action="store_true", help="Small diagnostic run; use a separate output directory")
    parser.add_argument("--step1", type=Path, help="Baseline run directory to reuse the exact focal split and predictions")
    parser.add_argument("--dry-run", action="store_true", help="Validate configuration and print plan without loading models")
    args = parser.parse_args()
    version = args.version if args.command == "train" else args.command
    cfg = json.loads((args.config or ROOT / "configs" / f"{version}.json").read_text())
    if args.pilot:
        if version == "eda":
            cfg.update(HEADER_LIMIT_PER_DOMAIN=20, ACOUSTIC_FILES_PER_DOMAIN=3, TAXON_FILES_PER_GROUP=3)
        else:
            cfg["pilot"] = True
    if args.variant:
        valid = {"v1": list("ABCD"), "v2": [f"V{i}" for i in range(7)], "v3": ["V0", "SE", "BGS", "SLOT"]}
        variant = args.variant.upper()
        if variant not in valid.get(version, []):
            parser.error(f"Invalid variant for {version}: {variant}")
        cfg["variants"] = [variant]
    if version == "v3" and (not cfg.get("variants") or set(cfg["variants"]) - {"V0", "SE", "BGS", "SLOT"}):
        parser.error("v3 supports only the V0 reference, SE, BGS and SLOT")
    # Notebook-derived Dataset classes use runtime experiment state. Zero workers is
    # portable across Windows spawn and Linux, and avoids copying that state.
    if version != "eda":
        cfg["workers"] = 0
        if cfg.get("resume_from"):
            parser.error("Use an existing --output with the same configuration to resume; legacy resume_from is disabled")
    data = args.data.resolve()
    for name in ["train.csv", "taxonomy.csv", "sample_submission.csv", "train_soundscapes_labels.csv"]:
        if not (data / name).is_file():
            parser.error(f"Missing dataset file: {data / name}")
    step1 = args.step1.resolve() if args.step1 else None
    if step1 and not (step1 / "reports" / "split.json").exists():
        parser.error("--step1 must contain reports/split.json")
    out = (args.output or ROOT / "outputs" / (version + ("_pilot" if cfg.get("pilot") else ""))).resolve()
    identity = {"version": version, "config": cfg, "data": str(data), "step1": str(step1) if step1 else None,
                "synthetic_apn": bool(os.environ.get("BIRDCLEF_FAKE_APN")),
                "synthetic_perch": bool(os.environ.get("BIRDCLEF_FAKE_PERCH"))}
    print(json.dumps({**identity, "output": str(out)}, indent=2))
    if args.dry_run:
        return
    prepare_run(out, identity)
    os.environ.update(BIRDCLEF_DATA=str(data), BIRDCLEF_OUT=str(out), BIRDCLEF_CFG=json.dumps(cfg), MPLBACKEND="Agg")
    if step1:
        os.environ["STEP1_DIR"] = str(step1)
    else:
        os.environ.pop("STEP1_DIR", None)
    module = "birdclef.eda.pipeline" if version == "eda" else f"birdclef.experiments.{version}"
    importlib.import_module(module).run()


if __name__ == "__main__":
    main()
