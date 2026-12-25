# Model Card — Barbell Exercise Classifier & Rep Counter

## Overview
| | |
|---|---|
| Task | Classify a wrist IMU recording into {bench, dead, ohp, row, squat, rest} and count repetitions |
| Classifier | scikit-learn `Pipeline`: PCA + K-means augmenter → feature selector → StandardScaler → MLP (1 hidden layer, 100 units, α = 1e-4) |
| Features | 120: 6 raw axes, 2 magnitudes, 3 PCA components, 16 rolling (1 s) stats, 88 FFT (2.8 s) features, 5 cluster indicators |
| Rep counter | Butterworth low-pass + prominence-filtered peak detection; signal/cutoff/prominence per exercise |
| Artifact | `models/exercise_classifier.joblib` (pipeline, labels, feature list, metrics, versions, training time) |

## Intended use
Post-set workout logging from a wrist-worn MetaMotion sensor (or one with the same CSV format,
12.5 Hz accelerometer in g, 25 Hz gyroscope in deg/s). Not intended for medical use, for
real-time feedback, or for exercises outside the five trained lifts.

## Training data
5 participants, 91 sets, 9,009 samples at 5 Hz (3,913 feature windows after overlap removal).
Heavy sets = 5 reps, medium sets = 10 reps.

## Evaluation
Model selection and all reported numbers use **leave-one-participant-out** cross-validation.

| Metric | Value |
|---|---|
| Accuracy, unseen participant (mean of 5 folds) | 96.9 % (± 4.1) |
| Macro-F1, unseen participant | 0.98 |
| Worst participant | 91 % |
| Random-split accuracy (for reference only — leaks) | 99.8 % |
| Rep count MAE, unseen participant | 0.60 reps (87 % within ±1) |

Exact current values are regenerated on every pipeline run in `reports/metrics/`.

## Model choice
MLP, logistic regression, random forest and KNN score within 1 point of each other on unseen
participants — less than the per-participant spread — so the choice is not statistically meaningful.
The pipeline selects the top LOPO score automatically.

## Known failure modes
- Bench press and overhead press are confused occasionally (similar pressing motion).
- Squat rep counts are off by ~1.5 on average; OHP by ~1.
- Recordings shorter than ~4 s are rejected (one full frequency window is needed).
- Sensor placement/orientation different from the training setup (left wrist) is untested.

## Ethical considerations
Data is from a small, non-diverse group (5 people). Accuracy for other body types, skill levels
and lifting styles is unknown; the model should be re-validated before any product use.
