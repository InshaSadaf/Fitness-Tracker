"""Inference — raw MetaMotion recording -> exercise + rep count.

Usage:
    python -m src.models.predict_model --acc path/to/Accelerometer.csv --gyr path/to/Gyroscope.csv

The same functions used to build the training data are reused here
(process_recording -> engineer_recording_features), so serving can't drift from training.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODEL_FILE, load_config, path
from src.data.make_dataset import process_recording
from src.features.build_features import engineer_recording_features
from src.models.count_repetitions import count_reps, load_rep_params
from src.utils.logger import get_logger

log = get_logger(__name__)
MIN_ROWS = 20  # ~4 s of data: enough for one full 2.8 s frequency window plus filtering


class ModelNotFoundError(FileNotFoundError):
    pass


@lru_cache(maxsize=1)
def load_artifact(model_path: str | None = None) -> dict:
    p = Path(model_path) if model_path else path("models") / MODEL_FILE
    if not p.exists():
        raise ModelNotFoundError(f"No trained model at {p}. Run `make pipeline` first.")
    return joblib.load(p)


def predict_recording(acc_raw: pd.DataFrame, gyr_raw: pd.DataFrame, model_path: str | None = None) -> dict:
    cfg = load_config()
    artifact = load_artifact(model_path)
    signal = process_recording(acc_raw, gyr_raw, cfg["data"]["resample_rule"])
    if len(signal) < MIN_ROWS:
        raise ValueError(f"Recording too short: {len(signal)} samples after resampling, need >= {MIN_ROWS} (~4 s).")

    feats = engineer_recording_features(signal, cfg).dropna()
    pipe = artifact["pipeline"]
    window_pred = pipe.predict(feats)
    proba = pd.DataFrame(pipe.predict_proba(feats), columns=pipe.classes_).mean().sort_values(ascending=False)
    exercise = str(proba.index[0])  # average probability over all windows of the recording

    reps = None
    if exercise != "rest":
        p = load_rep_params().get(exercise, {"column": "acc_r", "cutoff": cfg["reps"]["cutoff"]})
        reps, _ = count_reps(signal, p["column"], p["cutoff"], p.get("prominence", 0.0))

    return {
        "exercise": exercise,
        "confidence": round(float(proba.iloc[0]), 4),
        "probabilities": {k: round(float(v), 4) for k, v in proba.items()},
        "repetitions": reps,
        "duration_seconds": round((signal.index[-1] - signal.index[0]).total_seconds(), 1),
        "n_windows": int(len(window_pred)),
        "window_agreement": round(float((window_pred == exercise).mean()), 4),
        "model": artifact["metrics"]["model"],
        "model_trained_at": artifact["trained_at"],
    }


def predict_files(acc_csv: str | Path, gyr_csv: str | Path, model_path: str | None = None) -> dict:
    return predict_recording(pd.read_csv(acc_csv), pd.read_csv(gyr_csv), model_path)


def main() -> None:
    ap = argparse.ArgumentParser(description="Classify a barbell exercise and count reps from raw sensor CSVs")
    ap.add_argument("--acc", required=True, help="Accelerometer CSV (MetaMotion export)")
    ap.add_argument("--gyr", required=True, help="Gyroscope CSV (MetaMotion export)")
    ap.add_argument("--model", default=None, help="Path to a model artifact (default: models/)")
    args = ap.parse_args()
    print(json.dumps(predict_files(args.acc, args.gyr, args.model), indent=2))


if __name__ == "__main__":
    main()
