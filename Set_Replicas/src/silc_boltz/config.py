"""Carga de config.yaml y resolucion de rutas relativas a la raiz del proyecto."""
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "config.yaml"


def load_config(path=None):
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    base = path.resolve().parent
    cfg["prediction_roots"] = [base / p for p in cfg["prediction_roots"]]
    for key in ("references_dir", "apo_references_dir", "results_dir", "pocket_classification"):
        if key in cfg:
            cfg[key] = base / cfg[key]
    if "rnp" in cfg:
        cfg["rnp"] = {k: base / v for k, v in cfg["rnp"].items()}
    if "interactions" in cfg:
        for key in ("repo", "config"):
            cfg["interactions"][key] = base / cfg["interactions"][key]
    return cfg
