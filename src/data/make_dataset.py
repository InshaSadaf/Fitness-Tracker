"""Stage 1 — Raw MetaMotion CSVs -> one time-aligned, resampled dataset.

Input : data/raw/MetaMotion/*.csv  (one accelerometer + one gyroscope file per set)
Output: data/interim/01_data_processed.pkl

The interactive exploration that led to this lives in
notebooks/exploration/01_make_dataset_exploration.py.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from src.config import DATA_PROCESSED, load_config, path
from src.utils.logger import get_logger

log = get_logger(__name__)

SENSOR_COLS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
META_COLS = ["participant", "label", "category", "set"]
_RAW_DROP = ["epoch (ms)", "time (01:00)", "elapsed (s)"]


def parse_filename(file: str | Path) -> dict[str, str]:
    """'A-bench-heavy2-rpe8_MetaWear_...csv' -> participant A, label bench, category heavy.

    Uses the file *name* only (pathlib), so it works on Windows and Linux alike —
    the old version split on a hard-coded '..\\MetaMotion\\' prefix.
    """
    name = Path(file).name.split("_MetaWear")[0]
    parts = name.split("-")
    return {
        "participant": parts[0],
        "label": parts[1],
        "category": re.sub(r"\d+$", "", parts[2]),
    }


def _to_time_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.index = pd.to_datetime(df["epoch (ms)"], unit="ms")
    df.index.name = "epoch (ms)"
    return df.drop(columns=[c for c in _RAW_DROP if c in df.columns])


def read_data_from_files(files: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read all CSVs, tag them with metadata and give every recording a set id."""
    acc_frames, gyr_frames = [], []
    acc_set = gyr_set = 1
    for f in sorted(files):  # sorted -> deterministic set ids on every OS
        meta = parse_filename(f)
        df = pd.read_csv(f)
        for k, v in meta.items():
            df[k] = v
        if "Accelerometer" in f.name:
            df["set"] = acc_set
            acc_set += 1
            acc_frames.append(df)
        elif "Gyroscope" in f.name:
            df["set"] = gyr_set
            gyr_set += 1
            gyr_frames.append(df)
    return _to_time_index(pd.concat(acc_frames)), _to_time_index(pd.concat(gyr_frames))


def merge_sensors(acc_df: pd.DataFrame, gyr_df: pd.DataFrame) -> pd.DataFrame:
    """Column-wise merge on timestamp. Metadata comes from the accelerometer side."""
    acc = acc_df.iloc[:, :3].copy()
    acc.columns = SENSOR_COLS[:3]
    gyr = gyr_df.iloc[:, :3].copy()
    gyr.columns = SENSOR_COLS[3:]
    meta = acc_df[[c for c in META_COLS if c in acc_df.columns]]
    merged = pd.concat([acc, gyr, meta], axis=1, sort=True)
    return merged


def resample(df: pd.DataFrame, rule: str = "200ms") -> pd.DataFrame:
    """Bring 12.5 Hz acc + 25 Hz gyr onto one grid. Done per day so we never create
    empty rows for the hours between recording sessions."""
    agg = {c: "mean" for c in SENSOR_COLS}
    agg.update({c: "last" for c in META_COLS if c in df.columns})
    days = [g for _, g in df.groupby(pd.Grouper(freq="D"))]
    out = pd.concat([d.resample(rule).agg(agg).dropna() for d in days if len(d)])
    if "set" in out.columns:
        out["set"] = out["set"].astype(int)
    return out


def process_recording(acc_raw: pd.DataFrame, gyr_raw: pd.DataFrame, rule: str = "200ms") -> pd.DataFrame:
    """Single (acc, gyr) recording -> resampled sensor frame. Used at inference time,
    so a new upload goes through exactly the same steps as the training data."""
    acc, gyr = _to_time_index(acc_raw), _to_time_index(gyr_raw)
    merged = merge_sensors(acc, gyr)[SENSOR_COLS]
    out = merged.resample(rule).mean().dropna()
    return out


def main() -> pd.DataFrame:
    cfg = load_config()
    files = list(path("raw_data").glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {path('raw_data')}")
    log.info("Reading %d raw files", len(files))
    acc_df, gyr_df = read_data_from_files(files)
    merged = merge_sensors(acc_df, gyr_df)
    data = resample(merged, cfg["data"]["resample_rule"])
    out = path("interim") / DATA_PROCESSED
    data.to_pickle(out)
    log.info("Saved %s rows x %s cols -> %s", *data.shape, out.relative_to(out.parents[2]))
    log.info("Rows per label: %s", data["label"].value_counts().to_dict())
    return data


if __name__ == "__main__":
    main()
