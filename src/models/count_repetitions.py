"""Stage 5 — Repetition counting.

Input : data/interim/01_data_processed.pkl
Output: reports/metrics/rep_params.json, reports/metrics/rep_counting.json,
        reports/figures/rep_counting_example.png

Method: each rep is one up-down cycle, so after a strong low-pass filter (removes
everything faster than ~one rep) the number of local maxima equals the number of reps.
The best signal and cutoff differ per lift (a row is a pull, a squat is a vertical
movement), so both are chosen per exercise from a small grid.

Honest evaluation: parameters are tuned with leave-one-participant-out — for each
person, the grid search only sees the other four people, and the error is measured on
the held-out person. The final parameters (tuned on everyone) are saved for inference.
Ground truth: heavy sets = 5 reps, medium sets = 10 reps (the data-collection protocol).
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from src.config import DATA_PROCESSED, load_config, path
from src.features.build_features import add_magnitudes, lowpass
from src.utils.logger import get_logger

log = get_logger(__name__)

FS = 5.0
ORDER = 10
CANDIDATE_COLUMNS = ["acc_r", "gyr_r", "acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
CANDIDATE_CUTOFFS = [0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7]
# minimum peak prominence as a fraction of the signal range: ignores half-reps / wobble at set start & end
CANDIDATE_PROMINENCE = [0.0, 0.1, 0.2, 0.3]
PARAMS_FILE = "rep_params.json"


def find_rep_peaks(signal: np.ndarray, prominence: float = 0.0) -> np.ndarray:
    rng = float(np.nanmax(signal) - np.nanmin(signal)) if len(signal) else 0.0
    peaks, _ = find_peaks(signal, prominence=prominence * rng if rng > 0 else None)
    return peaks


def count_reps(
    set_df: pd.DataFrame, column: str = "acc_r", cutoff: float = 0.4, prominence: float = 0.0
) -> tuple[int, pd.Series]:
    """Return (rep count, filtered signal) for one set of 200 ms sensor data."""
    df = set_df.copy()
    if column not in df.columns and column in ("acc_r", "gyr_r"):
        df = add_magnitudes(df)
    df[column] = df[column].interpolate(limit_direction="both")
    filtered = lowpass(df[[column]], [column], FS, cutoff, ORDER)[column]
    peaks = find_rep_peaks(filtered.to_numpy(), prominence)
    return int(len(peaks)), filtered


def _set_table(df: pd.DataFrame, expected: dict[str, int]) -> list[tuple]:
    sets = []
    for set_id, g in df.groupby("set"):
        g = g.sort_index()
        sets.append((set_id, g["label"].iloc[0], g["participant"].iloc[0], expected[g["category"].iloc[0]], g))
    return sets


def _grid_errors(sets: list[tuple]) -> pd.DataFrame:
    """Absolute error for every (set, column, cutoff) — computed once, reused by all folds."""
    rows = []
    for set_id, label, person, truth, g in sets:
        for col in CANDIDATE_COLUMNS:
            for cut in CANDIDATE_CUTOFFS:
                _, sig = count_reps(g, col, cut)
                for prom in CANDIDATE_PROMINENCE:
                    n = len(find_rep_peaks(sig.to_numpy(), prom))
                    rows.append((set_id, label, person, truth, col, cut, prom, n, abs(n - truth)))
    cols = ["set", "label", "participant", "truth", "column", "cutoff", "prominence", "pred", "abs_err"]
    return pd.DataFrame(rows, columns=cols)


def _best_params(grid: pd.DataFrame) -> dict[str, dict]:
    mae = grid.groupby(["label", "column", "cutoff", "prominence"])["abs_err"].mean().reset_index()
    best = mae.loc[mae.groupby("label")["abs_err"].idxmin()]
    return {
        r.label: {"column": r.column, "cutoff": float(r.cutoff), "prominence": float(r.prominence)}
        for r in best.itertuples()
    }


def load_rep_params() -> dict[str, dict]:
    """Tuned params if the pipeline has produced them, else the defaults in config.yaml."""
    f = path("reports") / "metrics" / PARAMS_FILE
    if f.exists():
        return json.loads(f.read_text())
    return load_config()["reps"]["per_exercise"]


def main() -> dict:
    cfg = load_config()
    out_dir = path("reports") / "metrics"
    out_dir.mkdir(exist_ok=True)
    df = pd.read_pickle(path("interim") / DATA_PROCESSED)
    df = add_magnitudes(df[df["label"] != "rest"])
    sets = _set_table(df, cfg["reps"]["expected"])
    log.info("Evaluating rep counting on %d sets", len(sets))
    grid = _grid_errors(sets)

    # Leave-one-participant-out evaluation of the whole tuning procedure
    held_out = []
    for person in sorted(grid["participant"].unique()):
        params = _best_params(grid[grid["participant"] != person])
        test = grid[grid["participant"] == person]
        for label, p in params.items():
            sel = test[
                (test["label"] == label)
                & (test["column"] == p["column"])
                & np.isclose(test["cutoff"], p["cutoff"])
                & np.isclose(test["prominence"], p["prominence"])
            ]
            held_out.append(sel)
    held_out = pd.concat(held_out)

    # Baseline: one global setting (acc_r, 0.4 Hz) for every exercise
    baseline = grid[(grid["column"] == "acc_r") & np.isclose(grid["cutoff"], 0.4) & (grid["prominence"] == 0)]

    final_params = _best_params(grid)
    (out_dir / PARAMS_FILE).write_text(json.dumps(final_params, indent=2))

    per_ex = held_out.groupby("label")["abs_err"].mean().round(3).to_dict()
    results = {
        "n_sets": len(sets),
        "baseline_mae_acc_r_0.4Hz": round(float(baseline["abs_err"].mean()), 3),
        "lopo_mae": round(float(held_out["abs_err"].mean()), 3),
        "lopo_exact_match_rate": round(float((held_out["abs_err"] == 0).mean()), 3),
        "lopo_within_1_rep_rate": round(float((held_out["abs_err"] <= 1).mean()), 3),
        "lopo_mae_per_exercise": per_ex,
        "final_params": final_params,
    }
    (out_dir / "rep_counting.json").write_text(json.dumps(results, indent=2))

    # Example plot: one set per exercise with detected peaks
    fig, axes = plt.subplots(1, 5, figsize=(18, 3.2))
    for ax, label in zip(axes, sorted(final_params), strict=False):
        set_id, _, _, truth, g = next(s for s in sets if s[1] == label)
        p = final_params[label]
        n, sig = count_reps(g, p["column"], p["cutoff"], p["prominence"])
        peaks = find_rep_peaks(sig.to_numpy(), p["prominence"])
        ax.plot(sig.to_numpy(), color="#2a6fdb")
        ax.plot(peaks, sig.to_numpy()[peaks], "o", color="#d1495b")
        ax.set_title(f"{label}: counted {n} / true {truth}", fontsize=10)
        ax.set_xticks([])
    fig.suptitle("Rep counting — low-pass filtered signal and detected peaks")
    fig.tight_layout()
    fig.savefig(path("figures") / "rep_counting_example.png", dpi=120)
    plt.close(fig)

    log.info("Baseline MAE (acc_r, 0.4 Hz everywhere): %.2f reps", results["baseline_mae_acc_r_0.4Hz"])
    log.info(
        "Tuned, unseen-participant MAE: %.2f reps | exact %.0f%% | within 1 rep %.0f%%",
        results["lopo_mae"],
        100 * results["lopo_exact_match_rate"],
        100 * results["lopo_within_1_rep_rate"],
    )
    log.info("Per exercise: %s", per_ex)
    return results


if __name__ == "__main__":
    main()
