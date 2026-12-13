import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.models.train_model import candidate_models, make_pipeline

COLS = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]


@pytest.mark.parametrize("name", list(candidate_models(0)))
def test_every_candidate_fits_on_string_labels(name):
    """Regression test: MLP early stopping broke on string labels in scikit-learn 1.7.x."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 6)), columns=COLS)
    y = pd.Series(np.array(["bench", "squat", "row"])[rng.integers(0, 3, 120)])
    pipe = make_pipeline(candidate_models(0)[name], COLS, load_config())
    pipe.fit(X, y)
    assert set(pipe.predict(X)) <= {"bench", "squat", "row"}
