"""Shared fixed Strict RNA control and source-fitted frozen NicheTrans replay."""

import argparse
import csv
import functools
import json
import sys
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
from sklearn.neighbors import NearestNeighbors

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
WORK = ROOT / "SCP-NET-work"
RUNS = WORK / "runs"
DATA = ROOT / "ST2P/data/processed/DGAT_final10_common9384_muon017_axis0_20261101"
BASE = RUNS / "relative_roughness_gated_runs"
MODELS = ("CognatePro", "DGAT", "DPAS-Graph", "NicheTrans", "SPINE")
FIXED_RHO, FIXED_LAMBDA, GRAPH_SEED = 0.5, 0.2, 42

sys.path[:0] = [
    str(WORK / "experiments/relative_roughness_gated_selection"),
]
from metrics import metrics, read_json
from run_strict_rna_calibration import LAMBDA_GRID, RHO_GRID, graph_weights, panel, pcc_by_protein

PANEL = read_json(ROOT / "configs/ten_dataset_common_panel_20261101.json")
PROTEINS = PANEL["adt_common_proteins"]
@functools.lru_cache(maxsize=1)
def genes():
    sections = [entry["dataset"] for entry in read_json(DATA / "prepared_manifest.json")["datasets"]]
    order = panel(DATA, sections, "rna_dgat.h5ad")
    assert set(order) == set(PANEL["rna_common_genes"])
    return order


def dense(x):
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32, order="C")


@functools.lru_cache(maxsize=None)
def labels(name):
    data = ad.read_h5ad(DATA / name / "adt_dgat_clr.h5ad")[:, PROTEINS]
    return dense(data.X), data.obs_names.tolist()


@functools.lru_cache(maxsize=None)
def graph(name, seed):
    data = ad.read_h5ad(DATA / name / "rna_dgat.h5ad")[:, genes()].copy()
    return graph_weights(dense(data.X), np.asarray(data.obsm["spatial"], dtype=np.float32), seed), data.obs_names.tolist()


def smooth(pred, g, rho, lam):
    nn, spatial, rna = g
    local = ((rho * spatial + (1 - rho) * rna)[..., None] * pred[nn]).sum(axis=1)
    return ((1 - lam) * pred + lam * local).astype(np.float32)


def cases():
    directions = read_json(ROOT / "configs/cognatepro_directions.json")
    for name, config in sorted(directions.items()):
        run = read_json(BASE / name / "results.json")
        yield {**run, "direction": name}, config


def other_direction(run, target):
    return run if run.startswith("same_") else run.removesuffix("_" + target) if run != "cross_holdout_GBM" else run


def niche_dir(direction):
    track = "nichetrans_10_dataset_20261102_corrected_breast_holdout" if direction == "cross_holdout_Breast_Cancer" else "nichetrans_10_dataset_20261101_fixed_panel"
    return RUNS / track / direction


def load(path):
    return np.load(path, allow_pickle=False)


def lines(path):
    return path.read_text(encoding="utf-8-sig").splitlines()


def read_spine_prediction(path):
    def axis(f, name):
        idx = f[name][f[name].attrs["_index"]]
        if isinstance(idx, h5py.Group):
            assert idx.attrs["encoding-type"] == "nullable-string-array" and not idx["mask"][:].any()
            idx = idx["values"]
        return idx.asstr()[:].tolist()

    with h5py.File(path, "r") as f:
        return axis(f, "obs"), axis(f, "var"), dense(f["X"][:])


def baseline(model, r, expected_obs, expected_truth):
    run, target = r["direction"], r["target"]
    direction = other_direction(run, target)
    obs = expected_obs
    heldout = False
    if model == "CognatePro":
        path = BASE / run / "target_source_selected_predictions.npy"
        pred = load(path)
        proteins = r["common_panel"]["proteins"]
        truth = None
    elif model == "SPINE":
        folder = ROOT / "results/SPINE_10_dataset_20261101/analysis_ready" / direction
        path = folder / f"{target}_predictions.npy"
        pred, truth = load(path), load(folder / f"{target}_truth.npy")
        annotated = folder / f"{target}_predictions.h5ad"
        if annotated.is_file():
            obs, proteins, h5_prediction = read_spine_prediction(annotated)
            np.testing.assert_allclose(pred, h5_prediction, atol=1e-6, rtol=0)
        else:
            reported = read_json(folder / f"{target}_metrics.json")["pearson_corrs"]
            proteins = [p["name"] for p in reported]
            # Array-only exports inherit the order only if truth matches below.
        heldout = True
    elif model == "DPAS-Graph":
        folder = RUNS / "dpas_graph_10_dataset_20261101_all_results" / direction
        path = folder / target / "protein_pred.npy"
        obs, proteins = (lines(path.parent / name) for name in ("spot_names.txt", "protein_names.txt"))
        pred, truth = load(path), load(path.parent / "protein_true.npy")
        heldout = True
    else:
        folder = niche_dir(direction) if model == "NicheTrans" else RUNS / "dgat_10_dataset_20261101_all_results" / direction
        run_record = read_json(folder / "results.json")
        proteins = run_record["proteins"]
        path = folder / f"{target}_predictions.npy"
        pred, truth = load(path), load(folder / f"{target}_truth.npy")
        heldout = True
    if heldout and model != "SPINE":
        recorded = read_json(folder / "results.json")
        assert set(recorded["sources"]) == set(r["sources"]) and target in recorded["targets"], (model, direction)
    assert len(set(obs)) == len(expected_obs) and set(obs) == set(expected_obs), (model, run)
    assert len(proteins) == 31 and set(proteins) == set(PROTEINS)
    columns = [proteins.index(p) for p in PROTEINS]
    pos = {x: i for i, x in enumerate(obs)}
    rows = [pos[x] for x in expected_obs]
    assert pred.shape == expected_truth.shape, (model, run, pred.shape, expected_truth.shape)
    assert np.isfinite(pred).all(), (model, run)
    if truth is not None:
        np.testing.assert_allclose(truth[np.ix_(rows, columns)], expected_truth, atol=2e-6, rtol=0, err_msg=f"{model} {run}")
    return np.ascontiguousarray(pred[np.ix_(rows, columns)], dtype=np.float32), str(path.relative_to(ROOT))


def save(name, rows, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / f"{name}.json").open("x", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, allow_nan=False)
    flat = []
    for r in rows:
        row = {k: v for k, v in r.items() if k not in {"raw", "strict", "lambdas"}}
        for prefix in ("raw", "strict"):
            row.update({f"{prefix}_{key}": val for key, val in r[prefix].items()})
        flat.append(row)
    with (output_dir / f"{name}.csv").open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def run_fixed(output_dir):
    rows = []
    for r, c in cases():
        target = r["target"]
        g, obs = graph(target, GRAPH_SEED)
        truth, truth_obs = labels(target)
        assert obs == truth_obs
        for model in MODELS:
            raw, source = baseline(model, r, obs, truth)
            row = dict(model=model, group=c["task_type"], direction=r["direction"], target=target, rho=FIXED_RHO,
                       lambda_value=FIXED_LAMBDA, prediction_source=source,
                       raw=metrics(raw, truth), strict=metrics(smooth(raw, g, FIXED_RHO, FIXED_LAMBDA), truth))
            rows.append(row)
        print("fixed", r["direction"], len(rows), flush=True)
    assert len(rows) == 90
    save("shared_fixed", rows, output_dir)


@functools.lru_cache(maxsize=4)
def niche_features(name, k):
    data = ad.read_h5ad(DATA / name / "rna_dgat.h5ad")[:, PANEL["rna_common_genes"]].copy()
    coords = np.asarray(data.obsm["spatial"], dtype=np.float32)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(coords).kneighbors(coords, return_distance=False)[:, 1:]
    return dense(data.X), nn, data.obs_names.tolist()


def niche_predictions(model, name, params, torch, device):
    x, nn, obs = niche_features(name, params["neighbors"])
    with torch.inference_mode():
        preds = []
        for i in range(0, len(x), params["batch_size"]):
            sl = slice(i, i + params["batch_size"])
            p = model(torch.from_numpy(x[sl]).to(device), torch.from_numpy(x[nn[sl]]).to(device))
            preds.append(p.cpu().numpy())
    return np.concatenate(preds), obs


def fit(source_info):
    best = (-np.inf, None, None)
    for rho in RHO_GRID:
        scores = np.zeros((len(LAMBDA_GRID), len(PROTEINS)), dtype=np.float64)
        counts = np.zeros_like(scores)
        for pred, truth, idx, g in source_info:
            nn, spatial, rna = g
            neighbors = ((rho * spatial + (1 - rho) * rna)[..., None] * pred[nn]).sum(axis=1)[idx]
            for i, lam in enumerate(LAMBDA_GRID):
                pcc = pcc_by_protein((1 - lam) * pred[idx] + lam * neighbors, truth[idx])
                valid = np.isfinite(pcc)
                scores[i, valid] += pcc[valid]
                counts[i, valid] += 1
        means = scores / np.maximum(counts, 1)
        selected = np.argmax(means, axis=0)
        score = float(means[selected, np.arange(len(PROTEINS))].mean())
        if score > best[0]:
            best = score, rho, LAMBDA_GRID[selected]
    return best


def run_niche(output_dir):
    import torch
    sys.path.insert(0, str(ROOT / "upstream/NicheTrans"))
    from model.nicheTrans import NicheTrans

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    results = []
    for direction, (r0, c0) in {other_direction(r["direction"], r["target"]): (r, c) for r, c in cases()}.items():
        folder = niche_dir(direction)
        result = read_json(folder / "results.json")
        params = result["official_parameters"]
        assert result["proteins"] == PROTEINS and set(result["sources"]) == set(r0["sources"])
        checkpoint = folder / "best_source_validation.pth"
        model = NicheTrans(source_length=len(genes()), target_length=len(PROTEINS),
                           noise_rate=params["noise_rate"], dropout_rate=params["dropout_rate"]).to(device)
        model.load_state_dict(torch.load(checkpoint, weights_only=True, map_location=device))
        model.eval()
        source_info = []
        for pos, name in enumerate(result["sources"]):
            pred, obs = niche_predictions(model, name, params, torch, device)
            truth, label_obs = labels(name)
            g, graph_obs = graph(name, params["seed"])
            assert obs == label_obs == graph_obs
            order = np.arange(len(pred))
            np.random.default_rng(params["seed"] + pos).shuffle(order)
            idx = order[:max(1, int(round(len(order) * 0.1)))]
            source_info.append((pred, truth, idx, g))
        # NicheTrans's archive scored the concatenated source validation centers.
        archived = result["best_source_validation_pcc_pro"]
        valid_pred = np.concatenate([p[i] for p, y, i, g in source_info])
        valid_truth = np.concatenate([y[i] for p, y, i, g in source_info])
        reproduced = float(np.nanmean(pcc_by_protein(valid_pred, valid_truth)))
        assert abs(reproduced - archived) < 2e-5, (direction, reproduced, archived)
        val_score, rho, lam = fit(source_info)
        for r, c in cases():
            name = r["target"]
            if other_direction(r["direction"], name) != direction:
                continue
            g, obs = graph(name, params["seed"])
            # Score archived target predictions; no new target model inference.
            truth, truth_obs = labels(name)
            assert obs == truth_obs
            raw, source = baseline("NicheTrans", r, obs, truth)
            results.append(dict(model="NicheTrans", group=c["task_type"], direction=r["direction"], target=name,
                                rho=rho, source_validation_score=val_score, frozen_validation_delta=abs(reproduced - archived),
                                lambdas=dict(zip(PROTEINS, lam.tolist())), prediction_source=source,
                                raw=metrics(raw, truth), strict=metrics(smooth(raw, g, rho, lam), truth)))
        del model
        print("source-fitted", direction, len(results), "rho", rho, "validation delta", abs(reproduced - archived), flush=True)
    assert len(results) == 18
    save("nichetrans_source_fitted", results, output_dir)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=["fixed", "niche"])
    cli.add_argument("--output-dir", type=Path, default=OUT / "recomputed")
    args = cli.parse_args()
    {"fixed": run_fixed, "niche": run_niche}[args.mode](args.output_dir)
