"""Benchmark metrics shared by the frozen-model comparisons."""

import json
import numpy as np
from scipy.stats import pearsonr, rankdata, spearmanr


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def row_pearson(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    den = np.sqrt(np.sum(a*a, axis=1) * np.sum(b*b, axis=1))
    return np.clip(np.divide(np.sum(a*b, axis=1), den, out=np.full(len(a), np.nan), where=den > 0), -1, 1)


def metrics(pred, truth):
    # Match the benchmark's per-protein and per-spot axes and constant mask.
    error = pred - truth
    use_pro = (pred.std(axis=0) > 0) & (truth.std(axis=0) > 0)
    use_spot = (pred.std(axis=1) > 0) & (truth.std(axis=1) > 0)
    return {
        "PCC-Pro": float(np.mean([pearsonr(p, t).statistic for p, t in zip(pred[:, use_pro].T, truth[:, use_pro].T)])),
        "PCC-Spot": float(np.nanmean(row_pearson(pred[use_spot], truth[use_spot]))),
        "Spearman-Pro": float(np.mean([spearmanr(p, t).statistic for p, t in zip(pred[:, use_pro].T, truth[:, use_pro].T)])),
        "Spearman-Spot": float(np.nanmean(row_pearson(rankdata(pred[use_spot], axis=1), rankdata(truth[use_spot], axis=1)))),
        "RMSE-Global": float(np.sqrt(np.mean(error**2))),
        "RMSE-Pro": float(np.sqrt(np.mean(error**2, axis=0)).astype(np.float64).mean()),
        "MAE-Global": float(np.mean(np.abs(error))),
        "MAE-Pro": float(np.abs(error).mean(axis=0).astype(np.float64).mean()),
    }
