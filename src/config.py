"""Load config.yaml and resolve every path relative to the project root.

Why: the original scripts used '../../data/...' and Windows backslashes, so they only
ran from one folder on one OS. Resolving from the project root makes every stage runnable
from anywhere (CLI, tests, Docker, CI).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


@lru_cache(maxsize=1)
def load_config(path: str | Path = CONFIG_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["paths"] = {k: PROJECT_ROOT / v for k, v in cfg["paths"].items()}
    for p in cfg["paths"].values():
        p.mkdir(parents=True, exist_ok=True)
    return cfg


def path(name: str) -> Path:
    return load_config()["paths"][name]


# Artifact file names shared across stages
DATA_PROCESSED = "01_data_processed.pkl"
DATA_NO_OUTLIERS = "02_outliers_removed_chauvenets.pkl"
DATA_FEATURES = "03_data_features.pkl"
MODEL_FILE = "exercise_classifier.joblib"
