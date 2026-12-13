from fastapi.testclient import TestClient

from api.main import app
from tests.conftest import requires_model

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] in {"ok", "degraded"}


@requires_model
def test_predict_squat(sample_files):
    acc, gyr = sample_files
    with open(acc, "rb") as fa, open(gyr, "rb") as fg:
        r = client.post("/predict", files={"accelerometer": fa, "gyroscope": fg})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["exercise"] == "squat"
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3
    assert 6 <= body["repetitions"] <= 12


@requires_model
def test_predict_rejects_wrong_columns(sample_files):
    with open(sample_files[1], "rb") as fg:
        r = client.post("/predict", files={"accelerometer": ("a.csv", b"foo,bar\n1,2\n"), "gyroscope": fg})
    assert r.status_code == 422


@requires_model
def test_predict_rejects_too_short(sample_frames):
    acc, gyr = sample_frames
    files = {
        "accelerometer": ("a.csv", acc.head(20).to_csv(index=False).encode()),
        "gyroscope": ("g.csv", gyr.head(40).to_csv(index=False).encode()),
    }
    assert client.post("/predict", files=files).status_code == 422
