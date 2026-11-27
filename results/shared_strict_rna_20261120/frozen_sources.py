"""Export source-only frozen predictions for the matched Strict RNA comparison."""

import argparse
import functools
import importlib.util
import json
import random
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

import anndata as ad
import h5py
import numpy as np
import torch


SPINE_GROUPS = {
    2: ("same_PBC_6835_to_6837", "same_PBC_6837_to_6835", "same_TNSL_D1_to_A1"),
    3: ("same_LN_A1_to_D1", "same_LN_D1_to_A1", "same_TNSL_A1_to_D1"),
    5: ("same_HumanTonsil_10x_to_AddOns", "same_HumanTonsil_AddOns_to_10x",
        "cross_holdout_LN", "cross_holdout_Tonsil", "cross_holdout_GBM"),
    6: ("cross_holdout_Breast_Cancer",),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dense(x):
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=np.float32, order="C")


def fold_order(n, seed, sorted_indices):
    i = np.random.default_rng(seed).permutation(n)[:max(1, int(round(.1 * n)))]
    return np.sort(i) if sorted_indices else i


def use_package(name, path):
    spec = importlib.util.spec_from_file_location(name, path / "__init__.py", submodule_search_locations=[str(path)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)


class Replay:
    def __init__(self, root, model, device, cache_spine_graph=False, reuse_dpas_graphs=False):
        self.model, self.device = model, device
        self.cache_spine_graph = cache_spine_graph
        self.reuse_dpas_graphs = reuse_dpas_graphs
        self.runs = root / "SCP-NET-work/runs"
        self.data = root / "ST2P/data/processed/DGAT_final10_common9384_muon017_axis0_20261101"
        self.panel = read(root / "configs/ten_dataset_common_panel_20261101.json")
        self.genes, self.proteins = self.panel["rna_common_genes"], self.panel["adt_common_proteins"]
        if model == "dgat":
            sys.path.insert(0, str(root / "upstream/DGAT"))
            from Model.dgat import Decoder_Protein, GATEncoder
            from utils.Graph_utils import create_pyg_data_no_protein
            self.gat_encoder, self.gat_decoder = GATEncoder, Decoder_Protein
            self.make_graph = create_pyg_data_no_protein
        elif model == "dpas":
            use_package("dpas", root / "upstream/DPAS-Graph/dpas-graph")
            from dpas.data.graph_dataset import cfg_tag, create_pyg_data_no_protein
            from dpas.models.dpas_graph import Decoder_Protein_MLP, DualAdaptiveEncoder
            self.gat_encoder, self.gat_decoder = DualAdaptiveEncoder, Decoder_Protein_MLP
            self.make_graph = create_pyg_data_no_protein
            self.dpas_cache_tag = cfg_tag()
        else:
            sys.path.insert(0, str(root / "upstream/SPINE"))
            from spine.data.dataset import SPData
            from spine.flow.interpolant import Interpolant
            from spine.model.denoiser import Denoiser
            self.sp_data, self.interpolant, self.denoiser = SPData, Interpolant, Denoiser
            self.genes = self.panel_order("rna_dgat.h5ad", set(self.genes))
            self.proteins = self.panel_order("adt_dgat_clr.h5ad", set(self.proteins))

    def panel_order(self, name, members):
        first = read(self.data / "prepared_manifest.json")["datasets"][0]["dataset"]
        a = ad.read_h5ad(self.data / first / name, backed="r")
        try:
            order = [x for x in a.var_names if x in members]
            assert set(order) == members
            return order
        finally:
            a.file.close()

    def jobs(self):
        for ver, names in SPINE_GROUPS.items():
            for name in names:
                if self.model == "spine":
                    d = self.runs / f"spine_10_dataset_20261101_v{ver}"
                    yield name, d / "models" / name / name, d / "data" / name / name
                    continue
                if name == "cross_holdout_Breast_Cancer":
                    tag = ("dgat_10_dataset_20261101_server_corrected_breast_retry_gpu2" if self.model == "dgat"
                           else "dpas_graph_10_dataset_20261102_corrected_breast_holdout")
                else:
                    tag = ("dgat_10_dataset_20261101_server" if self.model == "dgat"
                           else "dpas_graph_10_dataset_20261101_server")
                path = self.runs / tag / name
                if self.model == "dpas" and name == "same_LN_A1_to_D1":
                    path = self.runs / "dpas_graph_10_dataset_20261101_all_results" / name
                    if not path.is_dir():
                        continue
                yield name, path, None

    @functools.lru_cache(maxsize=2)
    def rna(self, name):
        a = ad.read_h5ad(self.data / name / "rna_dgat.h5ad")[:, self.genes].copy()
        return dense(a.X), np.asarray(a.obsm["spatial"], dtype=np.float32), np.array(a.obs_names, dtype=str)

    @functools.lru_cache(maxsize=10)
    def edges(self, name):
        x, coords, _ = self.rna(name)
        if self.model == "dpas" and self.reuse_dpas_graphs:
            return self.dpas_cached_edges(x, coords, name)
        return self.build_edges(x, coords, name)

    def dpas_cached_edges(self, x, coords, name):
        # Reuse only full-section RNA graphs generated by our fixed-panel runs.
        tracks = ("dpas_graph_10_dataset_20261102_corrected_breast_holdout",
                  "dpas_graph_10_dataset_20261101_server")
        for track in tracks:
            cached = sorted((self.runs / track).glob(
                f"*/graphs/target_{name}/*_9384_31_{self.dpas_cache_tag}_mrna_target.pth"))
            if not cached:
                continue
            path = cached[0]
            d = torch.load(path, map_location="cpu", weights_only=False)
            np.testing.assert_array_equal(d["mRNA"].x.numpy(), x)
            np.testing.assert_array_equal(d["mRNA"].pos.numpy(), coords)
            edge = d[("mRNA", "mRNA_knn", "mRNA")]
            print("REUSE_FULL_RNA_GRAPH", name, str(path), flush=True)
            return edge.edge_index, edge.edge_attr
        raise FileNotFoundError(f"No verified full RNA graph cache for {name}")

    def build_edges(self, x, coords, name):
        kwargs = {"sample_name": name} if self.model == "dpas" else {}
        d = self.make_graph(x, coords, device="cpu", **kwargs)
        edge = d[("mRNA", "mRNA_knn", "mRNA")]
        return edge.edge_index, edge.edge_attr

    def graph_models(self, path, params):
        hidden = params["hidden_dim"]
        if self.model == "dgat":
            enc = self.gat_encoder(len(self.genes), hidden, dropout=params["dropout"])
            dec = self.gat_decoder(hidden, self.proteins, dropout=0)
            weights = torch.load(path / "best_state.pt", map_location="cpu", weights_only=True)
            enc.load_state_dict(weights["em"])
            dec.load_state_dict(weights["dp"])
        else:
            enc = self.gat_encoder(in_channels=len(self.genes), hidden_dim=hidden, dropout=params["dropout_rate"])
            dec = self.gat_decoder(hidden_dim=hidden, proteins_or_dim=len(self.proteins))
            enc.load_state_dict(torch.load(path / "best_encoder_mRNA.pth", map_location="cpu", weights_only=True))
            dec.load_state_dict(torch.load(path / "best_decoder_protein.pth", map_location="cpu", weights_only=True))
        return enc.to(self.device).eval(), dec.to(self.device).eval()

    @torch.inference_mode()
    def graph_forward(self, x, edges, enc, dec):
        ei, ea = edges
        return dec(enc(torch.from_numpy(x).to(self.device), ei.to(self.device), ea.to(self.device))).cpu().numpy()

    @torch.inference_mode()
    def spine_forward(self, x, coords, model, flow, cfg, seed):
        torch.manual_seed(seed)
        zero = torch.zeros((len(x), len(self.proteins)))
        sp = self.sp_data(torch.from_numpy(x), zero, torch.tensor(coords), cosine_features=None)
        features = sp.features[None].to(self.device)
        pos = sp.coords[None].to(self.device)
        z = flow.sample_from_prior((1, len(x), len(self.proteins))).to(self.device)
        ts = torch.linspace(.01, 1., cfg.n_sample_steps, device="cpu")[:, None].to(self.device)
        build_graph = model.backbone._build_graph
        prepared_graph = None
        inputs = None

        def fixed_graph(coords, batch_idx, graph_features, n_neighbors, exclude_self=True):
            nonlocal prepared_graph, inputs
            if prepared_graph is None:
                inputs = (coords, batch_idx, graph_features, n_neighbors, exclude_self)
                prepared_graph = build_graph(*inputs)
            else:
                assert inputs[3:] == (n_neighbors, exclude_self)
                assert all(torch.equal(a, b) for a, b in zip(inputs[:3], (coords, batch_idx, graph_features)))
            return prepared_graph

        if self.cache_spine_graph:
            model.backbone._build_graph = fixed_graph
        try:
            for i, (t1, t2) in enumerate(zip(ts[:-1], ts[1:])):
                pred = model.inference(z, features, pos, t1, cosine_features=None, predict=True)
                if i < cfg.n_sample_steps - 2:
                    z = flow.denoise(pred, z, t1, t2 - t1)
        finally:
            if self.cache_spine_graph:
                del model.backbone._build_graph
        return pred.squeeze(0).cpu().numpy()

    def graph_job(self, path):
        result = read(path / "results.json")
        p = result["official_parameters"]
        seed = int(p["seed"])
        source, targets = result["sources"], result["targets"]
        assert len(source) == len(set(source)) and set(source).isdisjoint(targets)
        enc, dec = self.graph_models(path, p)
        payload = {}
        for pos, name in enumerate(source):
            x, coords, obs = self.rna(name)
            idx = fold_order(len(x), seed + pos, True)
            payload[f"{pos}_obs"] = obs
            payload[f"{pos}_val"] = idx
            payload[f"{pos}_pred"] = self.graph_forward(x, self.edges(name), enc, dec)
            payload[f"{pos}_historical_graph_val_pred"] = self.graph_forward(x[idx], self.build_edges(x[idx], coords[idx], name), enc, dec)
        return dict(sources=source, targets=targets, seed=seed, best_epoch=result["best_epoch"],
                    historical_pcc=result.get("best_source_validation_pcc_pro",
                                              result.get("best_source_validation_pcc_pro_mean")),
                    reuse_dpas_graphs=self.reuse_dpas_graphs), payload

    def spine_job(self, path, prepared):
        cfg = SimpleNamespace(**read(path / "config.json"))
        manifest = read(prepared / "manifest.json")
        assert getattr(cfg, "normalize_method", None) in (None, "None")
        assert getattr(cfg, "rna_feature_normalize", None) in (None, "none", "None")
        assert cfg.prior_sampler == "gaussian"
        cfg.device = self.device
        sources, targets, seed = manifest["source_sections"], manifest["targets"], cfg.seed
        assert len(sources) == len(set(sources)) and set(sources).isdisjoint(targets)
        assert manifest["source_validation_ratio"] == .1
        assert manifest["validation_sample_ids"] == [n + "__val" for n in sources]
        ds = prepared / "dataset"
        assert read(ds / cfg.dataset / cfg.rna_gene_list) == self.genes
        assert read(ds / cfg.dataset / cfg.protein_list) == self.proteins
        model = self.denoiser(cfg)
        checkpoint = path / "split0/checkpoints/best.pth"
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model = model.to(self.device).eval()
        flow = self.interpolant(cfg.prior_sampler, device=str(self.device), normalize=False)
        payload = {}
        for pos, name in enumerate(sources):
            x, coords, obs = self.rna(name)
            idx = fold_order(len(x), seed + pos, False)
            val = name + "__val"
            embed = ds / "embed_dataroot" / cfg.dataset / val / "RNA_EMBED" / f"{val}.h5"
            with h5py.File(embed, "r") as f:
                assert "embeddings_pca" not in f
                np.testing.assert_array_equal(f["barcodes"][:].astype(str), obs[idx])
                np.testing.assert_array_equal(f["coords"][:], coords[idx])
            payload[f"{pos}_obs"] = obs
            payload[f"{pos}_val"] = idx
            payload[f"{pos}_pred"] = self.spine_forward(x, coords, model, flow, cfg, seed + pos)
        return dict(sources=sources, targets=targets, seed=seed, sample_steps=cfg.n_sample_steps,
                    spine_inference_seed_rule="saved seed + source position",
                    cache_spine_graph=self.cache_spine_graph), payload

    def run(self, out, requested):
        failed = []
        for name, path, prep in self.jobs():
            if requested and name not in requested:
                continue
            dest = out / f"{self.model}_{name}.npz"
            if dest.exists():
                continue
            try:
                print("START", self.model, name, flush=True)
                meta, payload = self.spine_job(path, prep) if prep else self.graph_job(path)
                meta.update(model=self.model, run=name, artifact=str(path), protein_order=self.proteins)
                for key, value in payload.items():
                    if key.endswith("_pred"):
                        assert value.ndim == 2 and value.shape[1] == 31 and np.isfinite(value).all(), key
                tmp = dest.with_suffix(".partial")
                try:
                    with tmp.open("xb") as f:
                        np.savez_compressed(f, metadata=np.array(json.dumps(meta)), **payload)
                    tmp.replace(dest)
                finally:
                    tmp.unlink(missing_ok=True)
                print("DONE", self.model, name, flush=True)
            except Exception:
                traceback.print_exc()
                failed.append(name)
        if failed:
            raise RuntimeError(f"{self.model} incomplete: {failed}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--model", choices=("dgat", "dpas", "spine"), required=True)
    cli.add_argument("--only", nargs="+")
    cli.add_argument("--device", default="cuda")
    cli.add_argument("--cache-spine-graph", action="store_true")
    cli.add_argument("--reuse-dpas-graphs", action="store_true")
    a = cli.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    Replay(a.root, a.model, torch.device(a.device), a.cache_spine_graph, a.reuse_dpas_graphs).run(a.out, a.only)
