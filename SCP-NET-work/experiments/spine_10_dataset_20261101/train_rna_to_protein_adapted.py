"""Run the pinned SPINE trainer with benchmark output and JSON handling."""

import hashlib
import sys
from pathlib import Path


UPSTREAM = Path(__file__).resolve().parents[3] / "upstream/SPINE"
SCRIPT = UPSTREAM / "spine/app/flow/train_rna_to_protein.py"
EXPECTED_SOURCE = '44345fbc0c83bdba066a28083a4f90e3d0b72f5ee53390f272322fe136e60870'
EDITS = (
    ('def _load_gene_list(path: str):', 'def _json_default(value):\n    """Serialize NumPy/PyTorch scalar metrics without changing model logic."""\n    if hasattr(value, "item"):\n        return value.item()\n    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")\n\n\ndef _load_gene_list(path: str):'),
    ('json.dump(res, f, indent=4, sort_keys=True)', 'json.dump(res, f, indent=4, sort_keys=True, default=_json_default)'),
    ('json.dump(results, f, indent=4, sort_keys=True)', 'json.dump(results, f, indent=4, sort_keys=True, default=_json_default)'),
    ('    exp_code = args.exp_code + f"_{get_current_time()}"', '    # Deterministic experiment directory for the server runner; the official\n    # model, optimizer, and training defaults remain unchanged.\n    exp_code = args.exp_code'),
    ('json.dump(vars(args), f, indent=4, sort_keys=True)', 'json.dump(vars(args), f, indent=4, sort_keys=True, default=_json_default)'),
)


def benchmark_source():
    source = SCRIPT.read_text(encoding="utf-8")
    if hashlib.sha256(source.encode("utf-8")).hexdigest() != EXPECTED_SOURCE:
        raise RuntimeError("Initialize the SPINE submodule at the pinned commit.")
    for old, new in EDITS:
        if source.count(old) != 1:
            raise RuntimeError("Unexpected SPINE trainer source.")
        source = source.replace(old, new, 1)
    return source


if __name__ == "__main__":
    if sys.version_info < (3, 10):
        raise SystemExit("Use Python 3.10 for SPINE with ST2P/environment/requirements-spine.txt.")
    if not SCRIPT.is_file():
        raise SystemExit("Initialize the pinned SPINE source with git submodule update --init --recursive.")
    sys.path.insert(0, str(UPSTREAM))
    exec(compile(benchmark_source(), str(__file__), "exec"), {"__name__": "__main__", "__file__": __file__})
