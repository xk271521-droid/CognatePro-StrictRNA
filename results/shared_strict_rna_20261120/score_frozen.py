"""Fit one common Strict RNA procedure on archived source-only predictions."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from compare import (
    MODELS, OUT, PROTEINS, baseline, cases, fit, graph, labels, metrics,
    other_direction, pcc_by_protein, read_json, save, smooth,
)


KEYS = {"dgat": "DGAT", "dpas": "DPAS-Graph", "spine": "SPINE"}


def evaluate(key):
    direction_cases = {}
    for r, c in cases():
        direction_cases.setdefault(other_direction(r["direction"], r["target"]), []).append((r, c))
    rows = []
    for direction, items in direction_cases.items():
        path = OUT / "source_predictions" / f"{key}_{direction}.npz"
        if not path.is_file():
            continue
        with np.load(path, allow_pickle=False) as pack:
            meta = json.loads(pack["metadata"].item())
            proteins = meta["protein_order"]
            assert len(proteins) == 31 and set(proteins) == set(PROTEINS)
            ordering = [proteins.index(p) for p in PROTEINS]
            seed = meta["seed"]
            targets = {r["target"] for r, _ in items}
            assert set(meta["targets"]) == targets and targets.isdisjoint(meta["sources"]), meta
            assert all(set(meta["sources"]) == set(r["sources"]) for r, _ in items), meta
            source_info, historical_pred, historical_truth = [], [], []
            for i, name in enumerate(meta["sources"]):
                truth, obs = labels(name)
                g, rna_obs = graph(name, seed)
                assert pack[f"{i}_obs"].tolist() == obs == rna_obs
                pred = pack[f"{i}_pred"][:, ordering]
                idx = pack[f"{i}_val"]
                assert pred.shape == truth.shape and np.isfinite(pred).all()
                assert np.all((idx >= 0) & (idx < len(obs))) and len(np.unique(idx)) == len(idx)
                source_info.append((pred, truth, idx, g))
                saved = f"{i}_historical_graph_val_pred"
                if saved in pack:
                    historical_pred.append(pack[saved][:, ordering])
                    historical_truth.append(truth[idx])
        archived = meta.get("historical_pcc")
        delta = None
        if historical_pred:
            replay_pcc = float(np.nanmean(pcc_by_protein(np.concatenate(historical_pred), np.concatenate(historical_truth))))
            delta = abs(replay_pcc - archived)
            assert delta < 5e-4, (key, direction, replay_pcc, archived)
        val_score, rho, lam = fit(source_info)
        print(key, direction, "fitted rho=", rho, "historical validation delta=", delta, flush=True)
        for r, c in items:
            name = r["target"]
            g, obs = graph(name, seed)
            truth, truth_obs = labels(name)
            assert obs == truth_obs
            raw, source = baseline(KEYS[key], r, obs, truth)
            rows.append(dict(model=KEYS[key], group=c["task_type"], direction=r["direction"], target=name, rho=rho,
                             source_validation_score=val_score, frozen_validation_delta=delta, checkpoint_source=meta["artifact"],
                             lambdas=dict(zip(PROTEINS, lam.tolist())), prediction_source=source,
                             raw=metrics(raw, truth), strict=metrics(smooth(raw, g, rho, lam), truth)))
    return rows


def aggregate(output_dir, partial=False):
    cog = read_json(OUT / "cognatepro_source_fitted.json")
    all_rows = list(cog)
    all_rows.extend(read_json(OUT / "nichetrans_source_fitted.json"))
    for key in KEYS:
        rows = evaluate(key) if partial and key == "dpas" else read_json(OUT / f"{key}_source_fitted.json")
        all_rows.extend(rows)
    if partial:
        all_rows = [r for r in all_rows if r["group"] == "same"]
        directions = {r["direction"] for r in all_rows if r["model"] == "CognatePro"}
        assert len(directions) == 8
    else:
        directions = {r["direction"] for r in cog}
        assert len(directions) == 18
    assert len(all_rows) == len(directions) * len(MODELS) and {(r["model"], r["direction"]) for r in all_rows} == {
        (m, d) for m in MODELS for d in directions
    }
    fields = {"PCC-Pro": 1, "RMSE-Global": -1, "MAE-Global": -1}
    grouping = {"same": 8} if partial else {"same": 8, "cross": 10, "all": 18}
    summaries = []
    for group, count in grouping.items():
        a = [r for r in all_rows if group == "all" or r["group"] == group]
        for m in MODELS:
            records = [r for r in a if r["model"] == m]
            assert len(records) == count
            summary = {"group": group, "model": m, "targets": count}
            for stage in ("raw", "strict"):
                summary.update({f"{stage}_{k}": statistics.mean(r[stage][k] for r in records) for k in records[0][stage]})
            for metric, sign in fields.items():
                summary[f"top_directions_{metric}"] = sum(
                    sign * r["strict"][metric] >= max(
                        sign * other["strict"][metric] for other in a if other["direction"] == r["direction"]
                    ) - 1e-6 for r in records
                )
            summaries.append(summary)
            print(m, group, " | ".join(f"{k} {summary[f'raw_{k}']:.6f} -> {summary[f'strict_{k}']:.6f}" for k in fields))
    detailed = []
    for r in all_rows:
        detailed.append({**{k: r[k] for k in ("model", "group", "direction", "target", "rho")},
                         **{f"{stage}_{k}": v for stage in ("raw", "strict") for k, v in r[stage].items()}})
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("five_model_source_fitted", detailed), ("five_model_grouped", summaries)):
        if partial:
            name += "_same_only"
        with (output_dir / f"{name}.csv").open("x", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=tuple(KEYS) + ("all",))
    cli.add_argument("--partial", action="store_true")
    cli.add_argument("--output-dir", type=Path, default=OUT / "recomputed")
    args = cli.parse_args()
    if args.mode == "all":
        aggregate(args.output_dir, args.partial)
    else:
        result = evaluate(args.mode)
        if args.partial:
            print("Partial target count:", len(result))
            for r in result:
                print(r["model"], r["direction"], r["strict"]["PCC-Pro"], r["strict"]["RMSE-Global"])
        else:
            assert len(result) == 18, (args.mode, len(result))
            save(f"{args.mode}_source_fitted", result, args.output_dir)
