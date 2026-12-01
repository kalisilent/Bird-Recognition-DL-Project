"""Plot supplied historical scalar scores. No confidence intervals are invented."""
from pathlib import Path
import argparse
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--version", choices=("v1", "v2", "v3"))
args = parser.parse_args()
for version in ([args.version] if args.version else ("v1", "v2", "v3")):
    folder = ROOT / "results" / version
    with (folder / "recorded.csv").open() as f:
        rows = list(csv.DictReader(f))
    metrics = [key for key in rows[0] if key != "model"]
    fig, axes = plt.subplots(1, len(metrics), figsize=(7 * len(metrics), 4.5), squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        bars = ax.barh([r["model"] for r in rows], [float(r[metric]) for r in rows], color="#3274a1")
        # Put the reported value inside each bar so scores near 1 stay in-frame.
        # Keep the source precision: three decimals in v1/v2, four in v3.
        decimals = 4 if version == "v3" else 3
        for bar, row in zip(bars, rows):
            value = float(row[metric])
            ax.text(value - 0.015, bar.get_y() + bar.get_height() / 2,
                    f"{value:.{decimals}f}", ha="right", va="center",
                    color="white", fontsize=10, fontweight="bold")
        ax.invert_yaxis()
        ax.set(xlim=(0, 1), xlabel="Macro ROC-AUC",
               title=metric.replace("_roc_auc", " ROC-AUC").capitalize().replace("roc-auc", "ROC-AUC"))
    title = ("v3: saved prototype run, 3,565 test recordings" if version == "v3"
             else f"{version}: historical reported scores (not locally reproduced)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(folder / "recorded_roc_auc.png", dpi=160)
    plt.close(fig)
