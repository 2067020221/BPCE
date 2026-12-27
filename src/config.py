"""Load shared parameters from config.json at the repository root."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ensure_dirs(cfg):
    """Create output directories so scripts run on a fresh checkout."""
    out = cfg.get("outputs", {})
    for key in ("results_dir", "docs_dir"):
        if key in out:
            (ROOT / out[key]).mkdir(parents=True, exist_ok=True)
    (ROOT / "figs").mkdir(parents=True, exist_ok=True)


def load_config():
    with open(ROOT / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    ensure_dirs(cfg)
    return cfg
