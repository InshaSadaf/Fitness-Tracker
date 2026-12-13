# 🏋️ Fitness Tracker — Barbell Exercise Classification & Rep Counting

[![CI](https://github.com/InshaSadaf/Fitness-Tracker/actions/workflows/ci.yml/badge.svg)](https://github.com/InshaSadaf/Fitness-Tracker/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%20|%203.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-pipeline-orange)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![Docker](https://img.shields.io/badge/deploy-Docker-2496ED)

An end-to-end machine-learning system that turns raw **wrist-worn accelerometer and gyroscope data**
(MbientLab MetaMotion) into **which barbell exercise was performed** and **how many repetitions** —
from raw CSV files to a tested, containerised REST API and an interactive demo.

| | Result (evaluated on **participants the model never saw**) |
|---|---|
| Exercise classification (bench, deadlift, OHP, row, squat, rest) | **96.9 % accuracy** · macro-F1 **0.98** |
| Repetition counting | **0.60 reps** mean absolute error · **87 %** of sets within ±1 rep |
| Inference latency (API, full recording) | ~75 ms |

![Demo](reports/figures/streamlit_demo.png)

---

## Why this project is more than a tutorial

1. **Honest evaluation — no data leakage.** Windows from the same set are ~90 % identical, so a
   random train/test split measures memorisation. All model selection uses **leave-one-participant-out
   (LOPO) cross-validation**: every score is computed on a person the model has never seen — the
   situation a real product faces with a new user.
2. **Leak-free feature fitting.** PCA and K-means are wrapped as scikit-learn transformers and fitted
   *inside* the CV folds, never on test data.
3. **No training/serving skew.** The exact same functions build the training data and process a
   new upload at inference time; the fitted pipeline ships as one versioned artifact.
4. **Reproducible, one-command pipeline** driven by `config.yaml`, with tests, linting, CI and Docker.

## Architecture

```mermaid
flowchart LR
    A[Raw MetaMotion CSVs<br/>acc 12.5 Hz · gyr 25 Hz] --> B[1 · make_dataset<br/>merge + resample 200 ms]
    B --> C[2 · remove_outliers<br/>Chauvenet per exercise]
    C --> D[3 · build_features<br/>low-pass · magnitudes ·<br/>rolling stats · FFT]
    D --> E[4 · train_model<br/>7 models × 4 feature sets<br/>LOPO CV + grid search]
    C2[01 resampled data] --> F[5 · count_repetitions<br/>per-exercise peak detection]
    E --> G[(model artifact<br/>.joblib)]
    F --> H[(rep params<br/>.json)]
    G --> I[predict_model]
    H --> I
    I --> J[FastAPI /predict]
    I --> K[Streamlit demo]
```

## Results

### Classification
![Model comparison](reports/figures/model_comparison.png)

| Feature set | Best LOPO accuracy |
|---|---|
| 1 · raw sensor axes (6) | 88.7 % |
| 2 · + magnitudes + PCA (11) | 89.4 % |
| 3 · + 1 s rolling mean / std (27) | 95.9 % |
| 4 · + FFT features + clusters (120) | **96.9 %** |

**Findings**
- **Features matter far more than the model.** Going from raw signals to temporal + frequency
  features adds ~8 points; the top four models (MLP, logistic regression, random forest, KNN)
  are within 1 point of each other — smaller than the spread between participants (± 4 points).
- **The random split overstates performance** (99.8 % vs 96.9 %) — exactly the leakage the LOPO protocol guards against.
- **Bench press ↔ overhead press** is the only notable confusion — both are pressing movements
  with a similar wrist trajectory.
- Generalisation varies by person (91 %–100 %); participant B, with the fewest sets, is hardest.
  More participants would help more than a bigger model.

![Confusion matrix](reports/figures/confusion_matrix.png)

### Repetition counting
A strong low-pass filter leaves one smooth cycle per rep; peaks are counted with a minimum prominence
to ignore half-reps at the start/end of a set. The signal, cutoff and prominence are tuned **per exercise**
with leave-one-participant-out.

| | MAE (reps) |
|---|---|
| Baseline — one setting for all lifts (`acc_r`, 0.4 Hz) | 1.17 |
| Tuned per exercise, evaluated on unseen participants | **0.60** |
| — row / bench / deadlift / OHP / squat | 0.00 / 0.16 / 0.36 / 1.05 / 1.53 |

![Rep counting](reports/figures/rep_counting_example.png)

## Quick start

```bash
git clone https://github.com/InshaSadaf/Fitness-Tracker.git && cd Fitness-Tracker
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements-dev.txt

make pipeline        # or: python -m src.pipeline.run_pipeline   (~2 min, CPU)
make test            # 16 tests
make predict         # classify a sample recording from the CLI
make api             # REST API  -> http://localhost:8000/docs
make app             # demo UI   -> http://localhost:8501
```

**Docker** (trains the model during the build, so the image is fully reproducible):
```bash
docker compose up --build      # API on :8000, demo on :8501
```

**API example**
```bash
curl -X POST localhost:8000/predict \
  -F accelerometer=@<recording>_Accelerometer_12.500Hz_1.4.4.csv \
  -F gyroscope=@<recording>_Gyroscope_25.000Hz_1.4.4.csv
```
```json
{"exercise": "row", "confidence": 0.996, "repetitions": 5, "duration_seconds": 9.2,
 "window_agreement": 1.0, "model": "mlp", "latency_ms": 73.3, "...": "..."}
```

## Project structure

```
├── config.yaml                 # every tunable parameter in one place
├── src/
│   ├── config.py               # config loading, OS-independent paths
│   ├── data/make_dataset.py    # stage 1 · raw CSVs -> aligned 5 Hz dataset
│   ├── features/
│   │   ├── remove_outliers.py  # stage 2 · IQR / Chauvenet / LOF
│   │   ├── build_features.py   # stage 3 · per-recording, stateless features
│   │   ├── transformers.py     # PCA + K-means as fitted sklearn transformers
│   │   ├── FrequencyAbstraction.py, TemporalAbstraction.py, DataTransformation.py
│   ├── models/
│   │   ├── train_model.py      # stage 4 · model selection, LOPO CV, artifact
│   │   ├── count_repetitions.py# stage 5 · rep counter + tuning
│   │   └── predict_model.py    # inference (CLI + library)
│   └── pipeline/run_pipeline.py
├── api/main.py                 # FastAPI service
├── app/streamlit_app.py        # interactive demo
├── tests/                      # pytest: data, features, leakage, reps, API, app
├── notebooks/exploration/      # original exploratory analysis
├── reports/figures, reports/metrics
├── Dockerfile, docker-compose.yml, Makefile, .github/workflows/ci.yml
└── MODEL_CARD.md
```

## Data
Collected with a MetaMotion sensor on the wrist by **5 participants (A–E)** performing barbell
bench press, deadlift, overhead press, row and squat in *heavy* (5 reps) and *medium* (10 reps)
sets, plus standing/sitting rest — 187 CSV files, 91 sets. Labels come from the file names.

## Limitations & next steps
- 5 participants is small; per-person accuracy varies, so results should be confirmed on new people.
- The zero-phase low-pass filter uses the whole recording — fine for post-set analysis, but a
  real-time watch app would need a causal filter and streaming windows.
- Squat and OHP rep counting are the weakest; a learned per-rep segmenter (e.g. 1D-CNN) is a natural next step.
- Form/quality feedback (e.g. RPE prediction from the `rpe` tags in file names) is unexplored.

## References
- Hoogendoorn, M. & Funk, B. (2018). *Machine Learning for the Quantified Self.* Springer.
- Project structure inspired by Cookiecutter Data Science; original series by Dave Ebbelaar.

---
*Author: Insha Sadaf*
