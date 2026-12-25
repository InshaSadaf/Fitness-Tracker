"""Stage 4 — Model selection, evaluation and training.

Input : data/interim/03_data_features.pkl
Output: models/exercise_classifier.joblib, reports/metrics/*.json|csv, reports/figures/*.png

Evaluation protocol (the important part):
  * Random split: the usual tutorial approach. Neighbouring windows from the SAME set
    end up in train and test, so this measures memorisation and is optimistic.
  * Leave-one-participant-out (LOPO) GroupKFold: every fold tests on a person the model
    has never seen. This is what a product shipped to new users would experience,
    so model selection is done on LOPO accuracy, not on the random split.
"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    f1_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import DATA_FEATURES, MODEL_FILE, load_config, path
from src.features.transformers import ColumnSelector, PCAClusterAugmenter
from src.utils.logger import get_logger

log = get_logger(__name__)
META = ["participant", "label", "category", "set"]


# ----------------------------------------------------------------- feature sets
def feature_sets(df: pd.DataFrame, n_pca: int, n_clusters: int) -> dict[str, list[str]]:
    basic = ["acc_x", "acc_y", "acc_z", "gyr_x", "gyr_y", "gyr_z"]
    square = ["acc_r", "gyr_r"]
    pca = [f"pca_{i + 1}" for i in range(n_pca)]
    time = [c for c in df.columns if "_temp_" in c]
    freq = [c for c in df.columns if ("_freq" in c) or ("_pse" in c)]
    cluster = [f"cluster_{k}" for k in range(n_clusters)]
    return {
        "1_basic": basic,
        "2_+magnitude+pca": basic + square + pca,
        "3_+temporal": basic + square + pca + time,
        "4_+frequency+cluster": basic + square + pca + time + freq + cluster,
    }


def candidate_models(seed: int) -> dict[str, object]:
    return {
        "random_forest": RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "knn": KNeighborsClassifier(n_neighbors=7),
        "decision_tree": DecisionTreeClassifier(random_state=seed),
        "naive_bayes": GaussianNB(),
        # early_stopping=False: scikit-learn 1.7.x crashes when early stopping validates on string labels
        # (TypeError in np.isnan). Stopping on training-loss plateau (n_iter_no_change) still applies.
        "mlp": MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=seed),
    }


def make_pipeline(model, columns: list[str], cfg: dict) -> Pipeline:
    f = cfg["features"]
    return Pipeline(
        [
            ("augment", PCAClusterAugmenter(n_components=f["pca_components"], n_clusters=f["n_clusters"])),
            ("select", ColumnSelector(columns)),
            ("scale", StandardScaler()),
            ("model", model),
        ]
    )


# ----------------------------------------------------------------- evaluation
def compare_models(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    t = cfg["training"]
    X, y, groups = df.drop(columns=META), df["label"], df["participant"]
    sets = feature_sets(df, cfg["features"]["pca_components"], cfg["features"]["n_clusters"])
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=t["test_size"], stratify=y, random_state=t["random_state"]
    )
    lopo = GroupKFold(n_splits=groups.nunique())

    rows = []
    for set_name, cols in sets.items():
        for model_name, model in candidate_models(t["random_state"]).items():
            pipe = make_pipeline(model, cols, cfg)
            pipe.fit(X_tr, y_tr)
            random_acc = accuracy_score(y_te, pipe.predict(X_te))
            pred = cross_val_predict(make_pipeline(model, cols, cfg), X, y, groups=groups, cv=lopo, n_jobs=1)
            per_person = pd.Series(pred == y.to_numpy()).groupby(groups.to_numpy()).mean()
            rows.append(
                {
                    "feature_set": set_name,
                    "model": model_name,
                    "n_features": len(cols),
                    "random_split_acc": round(random_acc, 4),
                    # mean of per-participant accuracy = same definition GridSearchCV uses
                    "lopo_acc": round(per_person.mean(), 4),
                    "lopo_std": round(per_person.std(), 4),
                    "lopo_macro_f1": round(f1_score(y, pred, average="macro"), 4),
                    "lopo_worst_participant_acc": round(per_person.min(), 4),
                }
            )
            log.info(
                "%-22s %-24s random=%.3f  LOPO=%.3f",
                set_name,
                model_name,
                random_acc,
                rows[-1]["lopo_acc"],
            )
    return pd.DataFrame(rows).sort_values("lopo_acc", ascending=False).reset_index(drop=True)


PARAM_GRIDS = {
    "random_forest": {
        "model__n_estimators": [200, 400],
        "model__min_samples_leaf": [1, 3],
        "model__max_features": ["sqrt", 0.3],
    },
    "hist_gradient_boosting": {"model__learning_rate": [0.05, 0.1], "model__max_leaf_nodes": [15, 31]},
    "logistic_regression": {"model__C": [0.1, 1.0, 10.0]},
    "knn": {"model__n_neighbors": [5, 9, 15], "model__weights": ["uniform", "distance"]},
    "decision_tree": {"model__max_depth": [5, 10, None], "model__min_samples_leaf": [1, 5]},
    "naive_bayes": {"model__var_smoothing": [1e-9, 1e-7]},
    "mlp": {"model__hidden_layer_sizes": [(50,), (100,), (100, 50)], "model__alpha": [1e-4, 1e-3]},
}


def plot_comparison(results: pd.DataFrame, out) -> None:
    best_per_model = results.loc[results.groupby("model")["lopo_acc"].idxmax()].sort_values("lopo_acc")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    y = np.arange(len(best_per_model))
    ax.barh(y - 0.2, best_per_model["random_split_acc"], 0.4, label="Random split (optimistic)", color="#b0b7c3")
    ax.barh(y + 0.2, best_per_model["lopo_acc"], 0.4, label="Unseen participant (LOPO)", color="#2a6fdb")
    ax.set_yticks(y, best_per_model["model"])
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel("Accuracy")
    ax.set_title("Model comparison — best feature set per model", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def main() -> dict:
    cfg = load_config()
    t = cfg["training"]
    metrics_dir = path("reports") / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    fig_dir = path("figures")

    df = pd.read_pickle(path("interim") / DATA_FEATURES)
    log.info("Training data: %d rows, %d participants", len(df), df["participant"].nunique())

    # 1) compare models x feature sets
    results = compare_models(df, cfg)
    results.to_csv(metrics_dir / "model_comparison.csv", index=False)
    plot_comparison(results, fig_dir / "model_comparison.png")
    best = results.iloc[0]
    log.info("Best by LOPO: %s on %s (%.3f)", best["model"], best["feature_set"], best["lopo_acc"])

    # 2) tune the winner with participant-grouped CV
    X, y, groups = df.drop(columns=META), df["label"], df["participant"]
    cols = feature_sets(df, cfg["features"]["pca_components"], cfg["features"]["n_clusters"])[best["feature_set"]]
    base = candidate_models(t["random_state"])[best["model"]]
    lopo = GroupKFold(n_splits=groups.nunique())
    search = GridSearchCV(
        make_pipeline(base, cols, cfg), PARAM_GRIDS[best["model"]], cv=lopo, scoring="accuracy", n_jobs=-1
    )
    search.fit(X, y, groups=groups)
    log.info("Tuned params: %s  LOPO CV acc=%.3f", search.best_params_, search.best_score_)

    # 3) honest hold-out report: train without one participant, test on them
    hold = t["holdout_participant"]
    tr, te = groups != hold, groups == hold
    holdout_pipe = make_pipeline(base, cols, cfg).set_params(**search.best_params_)
    holdout_pipe.fit(X[tr], y[tr])
    y_pred = holdout_pipe.predict(X[te])
    labels = sorted(y.unique())
    report = classification_report(y[te], y_pred, labels=labels, output_dict=True, zero_division=0)

    # Confusion matrix pooled over all 5 unseen-participant folds (more informative than one person)
    tuned = make_pipeline(base, cols, cfg).set_params(**search.best_params_)
    lopo_pred = cross_val_predict(tuned, X, y, groups=groups, cv=lopo, n_jobs=-1)
    per_person = pd.Series(lopo_pred == y.to_numpy()).groupby(groups.to_numpy()).mean().round(4)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ConfusionMatrixDisplay.from_predictions(y, lopo_pred, labels=labels, cmap="Blues", ax=ax, colorbar=False)
    ax.set_title("Confusion matrix — each participant predicted while unseen")
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    # 4) final model on ALL data (more people = better generalisation)
    final = search.best_estimator_
    final.fit(X, y)

    model_step = final.named_steps["model"]
    if hasattr(model_step, "feature_importances_"):
        imp = pd.Series(model_step.feature_importances_, index=cols).nlargest(15).sort_values()
        fig, ax = plt.subplots(figsize=(8, 5))
        imp.plot.barh(ax=ax, color="#2a6fdb")
        ax.set_title("Top 15 features")
        fig.tight_layout()
        fig.savefig(fig_dir / "feature_importance.png", dpi=130)
        plt.close(fig)

    metrics = {
        "model": best["model"],
        "feature_set": best["feature_set"],
        "n_features": len(cols),
        "best_params": {k.replace("model__", ""): str(v) for k, v in search.best_params_.items()},
        # machine-readable copy, used by train_fast() to rebuild the selected model without re-searching
        "best_params_raw": {k: list(v) if isinstance(v, tuple) else v for k, v in search.best_params_.items()},
        "random_split_accuracy": float(best["random_split_acc"]),
        "lopo_cv_accuracy_untuned": float(best["lopo_acc"]),
        "lopo_cv_accuracy_tuned": round(float(search.best_score_), 4),
        "holdout_participant": hold,
        "holdout_accuracy": round(float(accuracy_score(y[te], y_pred)), 4),
        "holdout_macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "holdout_per_class_f1": {k: round(v["f1-score"], 4) for k, v in report.items() if k in labels},
        "lopo_accuracy_per_participant": per_person.to_dict(),
        "lopo_macro_f1": round(float(f1_score(y, lopo_pred, average="macro")), 4),
    }
    artifact = {
        "pipeline": final,
        "labels": labels,
        "feature_columns": cols,
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
        "n_training_rows": len(df),
    }
    joblib.dump(artifact, path("models") / MODEL_FILE, compress=3)
    (metrics_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Saved model -> models/%s", MODEL_FILE)
    log.info(
        "Hold-out (%s) accuracy=%.3f  macro-F1=%.3f", hold, metrics["holdout_accuracy"], metrics["holdout_macro_f1"]
    )
    return metrics


def train_fast() -> dict:
    """Rebuild the model chosen by the last full evaluation (reports/metrics/metrics.json)
    without re-running the model comparison. Takes seconds instead of minutes; used to
    bootstrap a fresh deployment (e.g. Streamlit Community Cloud) where no model file exists.
    The reported metrics are those of the full evaluation run that selected the model."""
    cfg = load_config()
    metrics = json.loads((path("reports") / "metrics" / "metrics.json").read_text())
    df = pd.read_pickle(path("interim") / DATA_FEATURES)
    X, y = df.drop(columns=META), df["label"]
    cols = feature_sets(df, cfg["features"]["pca_components"], cfg["features"]["n_clusters"])[metrics["feature_set"]]
    params = {
        k: tuple(v) if k.endswith("hidden_layer_sizes") else v for k, v in metrics.get("best_params_raw", {}).items()
    }
    pipe = make_pipeline(candidate_models(cfg["training"]["random_state"])[metrics["model"]], cols, cfg)
    pipe.set_params(**params).fit(X, y)
    artifact = {
        "pipeline": pipe,
        "labels": sorted(y.unique()),
        "feature_columns": cols,
        "metrics": metrics,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__},
        "n_training_rows": len(df),
    }
    joblib.dump(artifact, path("models") / MODEL_FILE, compress=3)
    log.info("Fast-trained %s on %s -> models/%s", metrics["model"], metrics["feature_set"], MODEL_FILE)
    return metrics


if __name__ == "__main__":
    main()
