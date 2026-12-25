import pytest

from src.data.make_dataset import SENSOR_COLS, parse_filename, process_recording


@pytest.mark.parametrize(
    "name, expected",
    [
        (
            "A-bench-heavy2-rpe8_MetaWear_2019-01-11T16.10.08.270_C42732BE255C_Accelerometer_12.500Hz_1.4.4.csv",
            {"participant": "A", "label": "bench", "category": "heavy"},
        ),
        (
            "E-rest-standing_MetaWear_2019-01-18T18.25.39.382_C42732BE255C_Gyroscope_25.000Hz_1.4.41.csv",
            {"participant": "E", "label": "rest", "category": "standing"},
        ),
        (
            "data/raw/MetaMotion/C-row-medium_MetaWear_2019-01-14T15.01.39.689_C42732BE255C_Gyroscope_25.000Hz_1.4.4.csv",
            {"participant": "C", "label": "row", "category": "medium"},
        ),
    ],
)
def test_parse_filename(name, expected):
    assert parse_filename(name) == expected


def test_process_recording_resamples_to_5hz(sample_frames):
    out = process_recording(*sample_frames)
    assert list(out.columns) == SENSOR_COLS
    assert out.isna().sum().sum() == 0
    steps = out.index.to_series().diff().dropna().dt.total_seconds().round(3)
    assert steps.min() >= 0.2 and steps.mode()[0] == 0.2
