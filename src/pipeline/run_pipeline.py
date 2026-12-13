"""Run the whole pipeline, or a subset of stages, with one command.

python -m src.pipeline.run_pipeline                 # all stages
python -m src.pipeline.run_pipeline --stages train reps
"""

from __future__ import annotations

import argparse
import time

from src.data import make_dataset
from src.features import build_features, remove_outliers
from src.models import count_repetitions, train_model
from src.utils.logger import get_logger

log = get_logger("pipeline")

STAGES = {
    "data": make_dataset.main,
    "outliers": remove_outliers.main,
    "features": build_features.main,
    "train": train_model.main,
    "train_fast": train_model.train_fast,  # rebuild the already-selected model (deployment bootstrap)
    "reps": count_repetitions.main,
}


def run(stages: list[str]) -> None:
    t0 = time.perf_counter()
    for name in stages:
        log.info("=== stage: %s ===", name)
        t = time.perf_counter()
        STAGES[name]()
        log.info("=== %s done in %.1fs ===", name, time.perf_counter() - t)
    log.info("Pipeline finished in %.1fs", time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", choices=list(STAGES), default=[s for s in STAGES if s != "train_fast"])
    run(ap.parse_args().stages)


def bootstrap() -> None:
    """Fast path for a fresh server: data -> outliers -> features -> train_fast (~20 s).
    Rep-counting parameters come from the committed reports/metrics/rep_params.json."""
    run(["data", "outliers", "features", "train_fast"])


if __name__ == "__main__":
    main()
