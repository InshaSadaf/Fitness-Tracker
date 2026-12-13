"""Frequency-domain features over a sliding window (after Hoogendoorn & Funk, 2017, ch. 4).

Why: each lift has its own rhythm (a squat rep is slower than a row rep). A Fourier
transform over ~one rep of signal turns that rhythm into numbers a classifier can use.

This is a vectorised rewrite of the book's FourierTransformation: instead of a Python
rolling().apply() per column (slow), all windows are built at once with
numpy's sliding_window_view and transformed in a single rfft call.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


class FourierTransformation:
    def abstract_frequency(
        self, data_table: pd.DataFrame, cols: list[str], window_size: int, sampling_rate: float
    ) -> pd.DataFrame:
        """Adds, per column: max_freq, freq_weighted, pse and one amplitude per frequency bin.

        Each row gets the features of the window *ending* at that row (trailing window),
        so no future samples are used. The first window_size-1 rows are NaN.
        """
        freqs = np.round(np.fft.rfftfreq(window_size, d=1.0 / sampling_rate), 3)
        new_cols: dict[str, np.ndarray] = {}
        n = len(data_table)

        for col in cols:
            values = data_table[col].to_numpy(dtype=float)
            out_len = n - window_size + 1
            if out_len <= 0:
                windows = np.empty((0, window_size))
            else:
                windows = sliding_window_view(values, window_size)
            amps = np.abs(np.fft.rfft(windows, axis=1)) if len(windows) else np.empty((0, len(freqs)))

            def pad(x: np.ndarray) -> np.ndarray:
                return np.concatenate([np.full(window_size - 1, np.nan), x]) if len(x) else np.full(n, np.nan)

            amp_sum = amps.sum(axis=1)
            safe_sum = np.where(amp_sum == 0, np.nan, amp_sum)
            # Dominant frequency (ignore the DC component at 0 Hz)
            max_freq = freqs[1:][np.argmax(amps[:, 1:], axis=1)] if len(amps) else np.array([])
            freq_weighted = (amps * freqs).sum(axis=1) / safe_sum
            psd = amps**2 / window_size
            psd_norm = psd / np.where(psd.sum(axis=1, keepdims=True) == 0, np.nan, psd.sum(axis=1, keepdims=True))
            pse = -np.nansum(psd_norm * np.log(np.where(psd_norm > 0, psd_norm, 1)), axis=1)

            new_cols[f"{col}_max_freq"] = pad(max_freq)
            new_cols[f"{col}_freq_weighted"] = pad(freq_weighted)
            new_cols[f"{col}_pse"] = pad(pse)
            for i, f in enumerate(freqs):
                new_cols[f"{col}_freq_{f}_Hz_ws_{window_size}"] = pad(amps[:, i])

        return pd.concat([data_table, pd.DataFrame(new_cols, index=data_table.index)], axis=1)
