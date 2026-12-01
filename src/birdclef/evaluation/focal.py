"""Shared ROC-only focal reporting. No inferred Perch coverage when its outputs are absent."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from .roc import summarize, per_class_auc


def aggregate(state, scores):
    rows = state["ROWS"]["test"]
    ids = state["FIDX"][rows]
    order = np.argsort(ids, kind="stable")
    files, starts = np.unique(ids[order], return_index=True)
    y = np.zeros((len(files), state["C"]), np.int8)
    y[np.arange(len(files)), state["F_PRIMARY"][files]] = 1
    for i, f in enumerate(files):
        y[i, state["F_SECOND"][f]] = 1
    return y, np.maximum.reduceat(scores[order], starts, axis=0)


def report(state, scores, mask, coverage):
    cfg, out = state["CFG"], state["OUT"] / "reports"
    aggregated = {name: aggregate(state, s)[1] for name, s in scores.items()}
    y = aggregate(state, next(iter(scores.values())))[0]
    rows, boot = summarize(y, aggregated, mask, cfg.n_boot, cfg.seed)
    result = pd.DataFrame(rows).set_index("model")
    result.to_csv(out / "results.csv")
    per = pd.DataFrame({name: per_class_auc(y, s) for name, s in aggregated.items()}, index=state["CLASSES"])
    per.index.name = "class"
    per["in_comparison"] = mask
    per.to_csv(out / "per_species_roc_auc.csv")
    paired = []
    refs = [n for n in scores if n.endswith("as published") or n.startswith("V0 ")]
    for name in scores:
        for ref in refs:
            if name == ref:
                continue
            d = boot[name] - boot[ref]
            lo, hi = np.nanpercentile(d, [2.5, 97.5])
            paired.append(dict(model=name, reference=ref,
                roc_auc_difference=result.loc[name, "roc_auc"] - result.loc[ref, "roc_auc"],
                ci_low=lo, ci_high=hi, interval_excludes_zero=bool(lo > 0 or hi < 0)))
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    (out / "evaluation.json").write_text(json.dumps({"coverage": coverage,
        "recordings": len(y), "bootstrap_unit": "whole focal recording", "n_boot": cfg.n_boot,
        "metric": "macro ROC-AUC", "classes": np.asarray(state["CLASSES"])[mask].tolist()}, indent=2))
    np.savez_compressed(out / "clip_predictions.npz", labels=y, classes=np.asarray(state["CLASSES"]),
                        mask=mask, **{"score__"+k:v for k,v in aggregated.items()})
    fig, ax = plt.subplots(figsize=(9, max(3, len(result)*0.5)))
    ax.barh(result.index, result.roc_auc)
    ax.errorbar(result.roc_auc, np.arange(len(result)),
        xerr=[np.maximum(0, result.roc_auc-result.ci_low), np.maximum(0,result.ci_high-result.roc_auc)],
        fmt="none", color="black", capsize=3)
    ax.set(xlim=(0, 1), xlabel="Macro ROC-AUC (95% recording bootstrap interval)", title=coverage)
    fig.tight_layout(); fig.savefig(out / "roc_auc.png", dpi=160); plt.close(fig)
    print(result.to_string())
    state["RUN"]["roc_auc"] = result.to_dict()
    return result


def evaluate_v3(state):
    scores = dict(state["OURS"])
    mask = state["IS_BIRD"] & state["APN_KNOWS"]
    coverage = "Bird classes known to APN; Perch coverage unverified"
    step1 = state["STEP1"]
    if step1 is not None and (step1 / "reports" / "test_scores.npz").exists():
        with np.load(step1 / "reports" / "test_scores.npz", allow_pickle=False) as d:
            rows = state["ROWS"]["test"]
            if not (int(d["n_windows"]) == state["NW"] and np.array_equal(d["rows"], rows)
                    and np.array_equal(d["classes"], state["CLASSES"])
                    and np.array_equal(d["test_files"], state["W"]["filename"].to_numpy()[rows].astype(str))):
                raise ValueError("Baseline prediction rows, files or classes do not match this run")
            scores = {**{k[7:]:d[k] for k in d.files if k.startswith("score__") and k.endswith("as published")}, **scores}
            mask &= d["perch_knows"]
            coverage = "Bird classes verified as known to APN and Perch"
    return report(state, scores, mask, coverage)


def evaluate_baselines(state):
    scores = {k:v for k,v in state["SCORES"].items() if k.endswith("as published")}
    return report(state, scores, state["IS_BIRD"] & state["APN_KNOWS"] & state["PERCH_KNOWS"],
                  "Bird classes verified as known to APN and Perch")
