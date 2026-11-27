"""Input helpers imported by the CognatePro training script."""

import anndata as ad
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors


def corrected_knn(coords, k):
    """Query explicitly, then exclude self by identity (also handles ties)."""
    coords = np.asarray(coords)
    if not 0 < k < len(coords):
        raise ValueError(f"Require 0 < k < n_spots, got {k}, {len(coords)}")
    candidates = NearestNeighbors(n_neighbors=k + 1, n_jobs=1).fit(coords).kneighbors(
        coords, return_distance=False)
    index = np.stack([row[row != i][:k] for i, row in enumerate(candidates)])
    if index.shape != (len(coords), k) or np.any(index == np.arange(len(coords))[:, None]):
        raise AssertionError("Incorrect neighbour count or self retained")
    if not all(len(np.unique(row)) == k for row in index):
        raise AssertionError("Duplicate neighbour IDs")
    return index.astype(np.int64)


def feature_dropout(x, rate):
    """Independent RNA feature perturbation, active during training only."""
    return F.dropout(x, p=rate, training=True) if rate > 0 else x


def sample_key_padding_mask(batch_size, tokens, rate, device):
    """Mask neighbour tokens but always retain at least one token per spot."""
    if rate <= 0:
        return None
    mask = torch.rand(batch_size, tokens, device=device) < rate
    all_masked = mask.all(dim=1)
    if all_masked.any():
        rows = torch.where(all_masked)[0]
        keep = torch.randint(tokens, (len(rows),), device=device)
        mask[rows, keep] = False
    return mask


def panel(root, names, filename):
    axes = []
    for name in names:
        a = ad.read_h5ad(root / name / filename, backed="r")
        axes.append(list(map(str, a.var_names)))
        a.file.close()
    common = set.intersection(*(set(v) for v in axes))
    return [v for v in axes[0] if v in common]


def dense(x):
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32)
