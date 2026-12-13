import numpy as np
import pandas as pd

from src.config import load_config
from src.data.make_dataset import process_recording
from src.features.build_features import engineer_recording_features
from src.features.FrequencyAbstraction import FourierTransformation
from src.features.remove_outliers import mark_outliers_chauvenet
from src.features.TemporalAbstraction import NumericalAbstraction
from src.features.transformers import PCAClusterAugmenter


def test_fft_finds_dominant_frequency():
    fs, n = 5.0, 200
    t = np.arange(n) / fs
    df = pd.DataFrame({"x": np.sin(2 * np.pi * 1.0 * t)})  # 1 Hz sine
    out = FourierTransformation().abstract_frequency(df, ["x"], window_size=10, sampling_rate=fs)
    assert out["x_max_freq"].iloc[9:].round(2).eq(1.0).all()
    assert out["x_max_freq"].iloc[:9].isna().all()


def test_window_features_do_not_look_ahead():
    """Rolling + FFT features at row t must be identical whether or not rows after t exist."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=100)})

    def feats(d):
        d = NumericalAbstraction().abstract_numerical(d.copy(), ["x"], 5, "std")
        return FourierTransformation().abstract_frequency(d, ["x"], 14, 5.0)

    full, truncated = feats(df), feats(df.iloc[:60])
    pd.testing.assert_frame_equal(full.iloc[:60], truncated)


def test_recording_features_shape(sample_frames):
    sig = process_recording(*sample_frames)
    out = engineer_recording_features(sig, load_config()).dropna()
    assert len(out) == len(sig) - 13  # first 14-sample FFT window incomplete
    assert out.shape[1] > 100


def test_chauvenet_flags_extreme_value():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"v": np.r_[rng.normal(0, 1, 500), 25.0]})
    flagged = mark_outliers_chauvenet(df, "v")["v_outlier"]
    assert flagged.iloc[-1] and flagged.sum() < 5


def test_augmenter_is_fitted_only_on_train():
    rng = np.random.default_rng(1)
    cols = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
    train = pd.DataFrame(rng.normal(size=(300, 6)), columns=cols)
    test = pd.DataFrame(rng.normal(5, 1, size=(20, 6)), columns=cols)
    aug = PCAClusterAugmenter(n_components=3, n_clusters=4).fit(train)
    out = aug.transform(test)
    assert np.allclose(aug.mean_, train.mean().to_numpy())
    assert (out[[f"cluster_{k}" for k in range(4)]].sum(axis=1) == 1).all()
