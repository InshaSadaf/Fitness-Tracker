"""Stage 2 — Outlier removal.

Input : data/interim/01_data_processed.pkl
Output: data/interim/02_outliers_removed_chauvenets.pkl

IQR, Chauvenet and LOF were compared visually in
notebooks/exploration/03_outlier_exploration.py. Chauvenet, applied *per exercise*, was
chosen: sensor values are roughly normal within one exercise, and grouping by label
stops a heavy deadlift from being flagged just because it differs from resting.
Outliers become NaN (not dropped) so the time grid stays intact; they are interpolated
in the feature stage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import erf
from sklearn.neighbors import LocalOutlierFactor

from src.config import DATA_NO_OUTLIERS, DATA_PROCESSED, load_config, path
from src.utils.logger import get_logger

log = get_logger(__name__)


def mark_outliers_iqr(dataset: pd.DataFrame, col: str) -> pd.DataFrame:
    dataset = dataset.copy()
    q1, q3 = dataset[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    dataset[col + "_outlier"] = (dataset[col] < q1 - 1.5 * iqr) | (dataset[col] > q3 + 1.5 * iqr)
    return dataset


def mark_outliers_chauvenet(dataset: pd.DataFrame, col: str, C: float = 2) -> pd.DataFrame:
    """Vectorised Chauvenet's criterion (the loop version was O(n) Python calls)."""
    dataset = dataset.copy()
    mean, std, n = dataset[col].mean(), dataset[col].std(), len(dataset)
    if std == 0 or n == 0:
        dataset[col + "_outlier"] = False
        return dataset
    criterion = 1.0 / (C * n)
    deviation = (dataset[col] - mean).abs() / std
    high = deviation / np.sqrt(C)
    prob = 1.0 - 0.5 * (erf(high) - erf(-high))
    dataset[col + "_outlier"] = prob < criterion
    return dataset


def mark_outliers_lof(dataset: pd.DataFrame, columns: list[str], n: int = 20) -> pd.DataFrame:
    dataset = dataset.copy()
    lof = LocalOutlierFactor(n_neighbors=n)
    dataset["outlier_lof"] = lof.fit_predict(dataset[columns]) == -1
    return dataset


def remove_outliers(df: pd.DataFrame, cols: list[str], C: float = 2) -> pd.DataFrame:
    out = df.copy()
    for col in cols:
        for label in df["label"].unique():
            mask = df["label"] == label
            marked = mark_outliers_chauvenet(df.loc[mask], col, C)
            flagged = marked[col + "_outlier"]
            out.loc[flagged[flagged].index.intersection(out.index[mask]), col] = np.nan
            log.debug("Removed %d from %s for %s", int(flagged.sum()), col, label)
    return out


def main() -> pd.DataFrame:
    cfg = load_config()
    df = pd.read_pickle(path("interim") / DATA_PROCESSED)
    cols = cfg["data"]["sensor_cols"]
    cleaned = remove_outliers(df, cols, cfg["outliers"]["chauvenet_c"])
    n_removed = int(cleaned[cols].isna().sum().sum() - df[cols].isna().sum().sum())
    cleaned.to_pickle(path("interim") / DATA_NO_OUTLIERS)
    log.info("Chauvenet (per label): marked %d sensor values as NaN -> %s", n_removed, DATA_NO_OUTLIERS)
    return cleaned


if __name__ == "__main__":
    main()
