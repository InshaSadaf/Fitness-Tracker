"""Stage 3 — Feature engineering.

Input : data/interim/02_outliers_removed_chauvenets.pkl
Output: data/interim/03_data_features.pkl

Design choice: every feature here is computed *per recording (set)* and is stateless,
so the exact same function runs on a new upload at inference time (no training/serving
skew). Features that must be *fitted* on data (PCA, clustering) live in
src/features/transformers.py and are fitted inside the training pipeline on training
folds only, to avoid leaking test data into the features.

Steps per set:
  1. interpolate the NaNs left by outlier removal
  2. Butterworth low-pass filter (removes jitter, keeps the rep movement)
  3. magnitudes acc_r / gyr_r (orientation-independent: the sensor can sit rotated on the wrist)
  4. temporal features: rolling mean and std over 1 s
  5. frequency features: FFT over 2.8 s (~one rep)
Then rows with incomplete windows are dropped and every 2nd row is kept, because
neighbouring windows overlap ~90% and would otherwise look like duplicate samples.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA_FEATURES, DATA_NO_OUTLIERS, load_config, path
from src.features.DataTransformation import LowPassFilter
from src.features.FrequencyAbstraction import FourierTransformation
from src.features.TemporalAbstraction import NumericalAbstraction
from src.utils.logger import get_logger

log = get_logger(__name__)

SENSOR_COLS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
MAGNITUDE_COLS = ["acc_r", "gyr_r"]


def add_magnitudes(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["acc_r"] = np.sqrt(df["acc_x"] ** 2 + df["acc_y"] ** 2 + df["acc_z"] ** 2)
    df["gyr_r"] = np.sqrt(df["gyr_x"] ** 2 + df["gyr_y"] ** 2 + df["gyr_z"] ** 2)
    return df


def lowpass(df: pd.DataFrame, cols: list[str], fs: float, cutoff: float, order: int = 5) -> pd.DataFrame:
    df = df.copy()
    if len(df) <= 3 * (order + 1):  # filtfilt needs a minimum length; leave very short clips as-is
        return df
    lpf = LowPassFilter()
    for col in cols:
        df = lpf.low_pass_filter(df, col, fs, cutoff, order)
        df[col] = df.pop(col + "_lowpass")
    return df


def engineer_recording_features(recording: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Stateless features for ONE recording (time-ordered, 200 ms grid)."""
    f = (cfg or load_config())["features"]
    df = recording.copy()
    df[SENSOR_COLS] = df[SENSOR_COLS].interpolate(limit_direction="both")
    df = lowpass(df, SENSOR_COLS, f["sampling_frequency"], f["lowpass_cutoff"], f["lowpass_order"])
    df = add_magnitudes(df)

    cols = SENSOR_COLS + MAGNITUDE_COLS
    num = NumericalAbstraction()
    for agg in ("mean", "std"):
        df = num.abstract_numerical(df, cols, f["temporal_window"], agg)

    df = FourierTransformation().abstract_frequency(
        df, cols, f["frequency_window"], f["sampling_frequency"]
    )
    return df


def build_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    parts = [engineer_recording_features(g.sort_index(), cfg) for _, g in df.groupby("set")]
    feats = pd.concat(parts)
    before = len(feats)
    feats = feats.dropna()
    feats = feats.iloc[:: cfg["features"]["drop_overlap_every"]]
    log.info("Rows: %d -> %d after dropping incomplete windows and overlap", before, len(feats))
    return feats


def feature_columns(df: pd.DataFrame) -> list[str]:
    meta = {"participant", "label", "category", "set"}
    return [c for c in df.columns if c not in meta]


def main() -> pd.DataFrame:
    cfg = load_config()
    df = pd.read_pickle(path("interim") / DATA_NO_OUTLIERS)
    feats = build_features(df, cfg)
    feats.to_pickle(path("interim") / DATA_FEATURES)
    log.info("Saved %d rows x %d features -> %s", len(feats), len(feature_columns(feats)), DATA_FEATURES)
    return feats


if __name__ == "__main__":
    main()
