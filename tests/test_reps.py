import numpy as np
import pandas as pd
import pytest

from src.models.count_repetitions import count_reps


@pytest.mark.parametrize("n_reps", [5, 10])
def test_counts_synthetic_reps(n_reps):
    fs, rep_seconds = 5, 3.0
    n = int(n_reps * rep_seconds * fs)
    t = np.arange(n) / fs
    rng = np.random.default_rng(0)
    sig = -np.cos(2 * np.pi * t / rep_seconds) + rng.normal(0, 0.15, n)
    df = pd.DataFrame({"acc_y": sig}, index=pd.date_range("2024-01-01", periods=n, freq="200ms"))
    count, _ = count_reps(df, "acc_y", cutoff=0.5, prominence=0.2)
    assert count == n_reps
