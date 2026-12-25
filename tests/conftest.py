from pathlib import Path

import pandas as pd
import pytest

from src.config import MODEL_FILE, path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw" / "MetaMotion"
SAMPLE = "B-squat-medium1-rpe9_MetaWear_2019-01-11T17.09.32.694_C42732BE255C"


@pytest.fixture(scope="session")
def sample_files():
    return (
        RAW / f"{SAMPLE}_Accelerometer_12.500Hz_1.4.4.csv",
        RAW / f"{SAMPLE}_Gyroscope_25.000Hz_1.4.4.csv",
    )


@pytest.fixture(scope="session")
def sample_frames(sample_files):
    return pd.read_csv(sample_files[0]), pd.read_csv(sample_files[1])


requires_model = pytest.mark.skipif(
    not (path("models") / MODEL_FILE).exists(), reason="trained model not found; run `make pipeline`"
)
