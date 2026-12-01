"""Import saved v3 outputs without executing notebook cells."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

ROOT = Path(__file__).resolve().parents[1]


def output_text(cell):
    parts = []
    for output in cell.get("outputs", []):
        value = output.get("text", output.get("data", {}).get("text/plain", ""))
        parts.append("".join(value) if isinstance(value, list) else value)
    return "".join(parts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path)
    args = parser.parse_args()
    folder = ROOT / "results/v3"
    manifest_path = ROOT / "notebooks/original/manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = []
    tables = {}
    for kind, filename, cell_index, count in [
        ("prototypes", "birdclef2026-focal-prototypes-8v3b.ipynb", 20, 11),
        ("baselines", "birdclef2026-focal-baselines-v3a.ipynb", 17, 6),
    ]:
        source = args.source_dir / filename
        notebook = json.loads(source.read_text(encoding="utf-8"))
        archive = Path("notebooks/original") / filename
        shutil.copyfile(source, ROOT / archive)
        entry = dict(version="v3_" + kind + "_results", source_filename=filename,
                     archived_path=archive.as_posix(), sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        manifest = [m for m in manifest if m["archived_path"] != archive.as_posix()] + [entry]
        sources.append({**entry, "evaluation_cell_index_zero_based": cell_index})
        outputs = [{"cell_index_zero_based": i, "text": output_text(c)}
                   for i, c in enumerate(notebook["cells"]) if c.get("outputs")]
        (folder / f"{kind}_notebook_outputs.json").write_text(
            json.dumps(outputs, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        text = output_text(notebook["cells"][cell_index])
        rows = []
        for line in text.splitlines():
            match = re.match(r"^(.+?)\s{2,}(0\.\d+)\s+\[(0\.\d+), (0\.\d+)\]\s+(.*)$", line)
            if match:
                label, auc, low, high, rest = match.groups()
                rows.append(dict(model=label.strip(), focal_roc_auc=auc,
                                 ci95_low=low, ci95_high=high,
                                 remaining_printed_metrics=rest.strip()))
        assert len(rows) == count, (kind, len(rows))
        tables[kind] = rows
        (folder / f"{kind}_notebook_table.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    selected = {r["model"].split()[0]: r for r in tables["prototypes"]}
    # Preserve the previous secondary-source values, separate from this import.
    legacy = folder / "previous_reported.csv"
    if not legacy.exists():
        shutil.copyfile(folder / "recorded.csv", legacy)
        shutil.copyfile(folder / "provenance.json", folder / "previous_provenance.json")
    with (folder / "recorded.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "focal_roc_auc"])
        writer.writerows((key, selected[key]["focal_roc_auc"]) for key in ["V0", "SE", "BGS", "SLOT"])
    with (folder / "baselines_recorded.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "focal_roc_auc", "ci95_low", "ci95_high"])
        writer.writerows([r[k] for k in ["model", "focal_roc_auc", "ci95_low", "ci95_high"]] for r in tables["baselines"])
    paired_text = output_text(json.loads((args.source_dir / sources[0]["source_filename"]).read_text(encoding="utf-8"))["cells"][20])
    paired_rows = []
    for key in ["SE", "BGS", "SLOT"]:
        line = next(line for line in paired_text.splitlines() if re.match(r"^\d+\s+" + key + r"\s", line))
        m = re.search(r"\s(-?0\.\d+)\s+\[([+-]0\.\d+), ([+-]0\.\d+)\]\s+(yes|no)", line)
        assert m, line
        paired_rows.append([key, "V0", *m.groups()])
    with (folder / "paired_vs_v0.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "reference", "focal_roc_auc_diff", "ci95_low", "ci95_high", "ci_excludes_zero"])
        writer.writerows(paired_rows)
    provenance = {
        "status": "saved notebook outputs; not locally reproduced",
        "sources": sources,
        "precision": "exactly as printed; paired differences are not recomputed from rounded scalar scores",
        "prototype_run": {"train_recordings": 31984, "test_recordings": 3565, "train_windows": 59249, "test_windows": 14205,
                          "common_bird_mask_reported": 160, "perch_coverage_verified": False,
                          "baseline_outputs_attached": False, "bootstrap_resamples": 1000,
                          "slots_used_per_clip": {"BGS": 1.15, "SLOT": 6.00}, "slot_usage_threshold": "share > 5% of patches"},
        "baseline_run": {"train_recordings": 1162, "test_recordings": 376, "train_windows": 2147, "test_windows": 1563,
                         "saved_split_id": "0bf03d0e1fad", "common_birds": 160, "bootstrap_resamples": 1000,
                         "caveat": "pilot=false was printed, but a smaller saved split was reused; observed counts determine scope"},
        "external_paired_tests": "not available: supplied baseline and prototype runs use different test sets",
        "historical_secondary_sources": ["previous_reported.csv", "previous_provenance.json"],
        "scope": "Main report remains ROC-AUC for V0, SE, BGS and SLOT; full historical metrics and ablations are retained in notebook output/table JSON and original notebooks."
    }
    (folder / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("Imported 11 prototype rows, 6 baseline rows, 3 selected paired comparisons, and saved outputs from both notebooks.")


if __name__ == "__main__":
    main()
