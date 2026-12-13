"""REST API for the exercise classifier.

Run:  uvicorn api.main:app --reload       (docs at http://localhost:8000/docs)
"""

from __future__ import annotations

import io
import time

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from src.models.predict_model import ModelNotFoundError, load_artifact, predict_recording

app = FastAPI(
    title="Fitness Tracker API",
    description="Classifies barbell exercises and counts repetitions from wrist-worn IMU data (MetaMotion).",
    version="1.0.0",
)

REQUIRED_COLS = {"epoch (ms)", "x-axis (g)", "y-axis (g)", "z-axis (g)"}
REQUIRED_GYR_COLS = {"epoch (ms)", "x-axis (deg/s)", "y-axis (deg/s)", "z-axis (deg/s)"}
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class Prediction(BaseModel):
    exercise: str = Field(examples=["squat"])
    confidence: float = Field(ge=0, le=1)
    probabilities: dict[str, float]
    repetitions: int | None = Field(description="None when the activity is 'rest'")
    duration_seconds: float
    n_windows: int
    window_agreement: float = Field(description="Share of 2.8 s windows that agree with the final label")
    model: str
    model_trained_at: str
    latency_ms: float


async def _read_csv(upload: UploadFile, required: set[str], name: str) -> pd.DataFrame:
    raw = await upload.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{name} file larger than 10 MB")
    try:
        df = pd.read_csv(io.BytesIO(raw))
    except Exception as e:  # malformed CSV
        raise HTTPException(422, f"Could not parse {name} CSV: {e}") from e
    missing = required - set(df.columns)
    if missing:
        raise HTTPException(422, f"{name} CSV is missing columns: {sorted(missing)}")
    return df


@app.get("/health")
def health() -> dict:
    try:
        load_artifact()
        return {"status": "ok", "model_loaded": True}
    except ModelNotFoundError:
        return {"status": "degraded", "model_loaded": False}


@app.get("/model-info")
def model_info() -> dict:
    try:
        a = load_artifact()
    except ModelNotFoundError as e:
        raise HTTPException(503, str(e)) from e
    return {
        "labels": a["labels"],
        "n_features": len(a["feature_columns"]),
        "trained_at": a["trained_at"],
        "n_training_rows": a["n_training_rows"],
        "versions": a["versions"],
        "metrics": a["metrics"],
    }


@app.post("/predict", response_model=Prediction)
async def predict(
    accelerometer: UploadFile = File(..., description="MetaMotion accelerometer CSV"),
    gyroscope: UploadFile = File(..., description="MetaMotion gyroscope CSV"),
) -> Prediction:
    t0 = time.perf_counter()
    acc = await _read_csv(accelerometer, REQUIRED_COLS, "accelerometer")
    gyr = await _read_csv(gyroscope, REQUIRED_GYR_COLS, "gyroscope")
    try:
        result = predict_recording(acc, gyr)
    except ModelNotFoundError as e:
        raise HTTPException(503, str(e)) from e
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    return Prediction(**result, latency_ms=round((time.perf_counter() - t0) * 1000, 1))
