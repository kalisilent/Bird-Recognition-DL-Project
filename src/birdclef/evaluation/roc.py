"""Recording-level ROC-AUC with identical bootstrap samples for every model."""
import numpy as np
from scipy.stats import rankdata


def per_class_auc(y, scores):
    y, scores = np.asarray(y), np.asarray(scores)
    if y.shape != scores.shape or y.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Labels and finite scores must have identical [recording, class] shape")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("ROC labels must be binary")
    pos = y.sum(0)
    neg = len(y) - pos
    numerator = (rankdata(scores, axis=0) * y).sum(0) - pos * (pos + 1) / 2
    return np.divide(numerator, pos * neg, out=np.full(y.shape[1], np.nan), where=(pos * neg) > 0)


def macro_auc(y, scores, mask):
    values = per_class_auc(y, scores)[np.asarray(mask, bool)]
    return float(np.nanmean(values)) if np.isfinite(values).any() else float("nan")


def summarize(y, predictions, mask, n_boot=1000, seed=42):
    if not len(y) or n_boot < 1:
        raise ValueError("Need recordings and at least one bootstrap resample")
    rng = np.random.default_rng(seed)
    draws = [rng.integers(0, len(y), len(y)) for _ in range(n_boot)]
    rows, distributions = [], {}
    for name, scores in predictions.items():
        point = macro_auc(y, scores, mask)
        dist = np.array([macro_auc(y[b], scores[b], mask) for b in draws])
        distributions[name] = dist
        lo, hi = np.nanpercentile(dist, [2.5, 97.5])
        rows.append(dict(model=name, roc_auc=point, ci_low=lo, ci_high=hi,
                         species=int(np.isfinite(per_class_auc(y, scores)[mask]).sum())))
    return rows, distributions
