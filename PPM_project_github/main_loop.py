"""Sweep Markov orders 1-7 across all configured datasets.

Examples::

    python main_loop.py
    python main_loop.py --method proposed_case_wide
    python main_loop.py --method single_pm
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


# Configuration -------------------------------------------------------------
# Default method. It can also be selected with ``--method``.
EXPERIMENT_METHOD = "proposed"

# Keep the exception-rule threshold fixed while sweeping the Markov order.
ERROR_THRESHOLD = 0.50
ROUTER_LABEL_OOF_FOLDS = 5

# These columns are calculated in main.py for every method.  main_loop.py
# verifies them after each run so that an outdated result is never accepted.
REQUIRED_EVALUATION_COLUMNS = (
    "method_acc",
    "precision",
    "recall",
    "f1",
    "precision_macro",
    "recall_macro",
    "f1_macro",
)

DATASETS = (
    "Helpdesk.csv",
    "BPIC2012.csv",
    "BPI2013_Closed.csv",
    "BPIC2017.csv",
    "Hospital.csv",
    "BPIC2020_RFP.csv",
    "BPIC2020_PTC.csv",
    "Receipt.csv",
    "Sepsis.csv",
    "Road.csv",
)

MARKOV_ORDERS = tuple(range(1, 8))
# ---------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
MAIN_PATH = PROJECT_DIR / "main.py"
DATA_DIR = PROJECT_DIR / "data"
VALID_EXPERIMENT_METHODS = {
    "proposed", "proposed_case_wide", "single_pm"
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run Markov-order 1-7 experiments for every configured dataset."
        )
    )
    parser.add_argument(
        "--method",
        choices=sorted(VALID_EXPERIMENT_METHODS),
        default=EXPERIMENT_METHOD,
        help=f"Experiment method (default: {EXPERIMENT_METHOD}).",
    )
    return parser.parse_args()


def validate_inputs(experiment_method: str) -> None:
    if experiment_method not in VALID_EXPERIMENT_METHODS:
        raise ValueError(
            f"Unknown EXPERIMENT_METHOD: {experiment_method!r}. "
            f"Choose one of: {sorted(VALID_EXPERIMENT_METHODS)}"
        )
    if not MAIN_PATH.is_file():
        raise FileNotFoundError(f"main.py was not found: {MAIN_PATH}")

    missing = [name for name in DATASETS if not (DATA_DIR / name).is_file()]
    if missing:
        missing_text = "\n".join(f"  - {name}" for name in missing)
        raise FileNotFoundError(
            "The following dataset files were not found:\n" + missing_text
        )

    if not 0.0 <= ERROR_THRESHOLD <= 1.0:
        raise ValueError("ERROR_THRESHOLD must be between 0.0 and 1.0.")
    if ROUTER_LABEL_OOF_FOLDS < 2:
        raise ValueError("ROUTER_LABEL_OOF_FOLDS must be at least 2.")
    if any(not 1 <= order <= 7 for order in MARKOV_ORDERS):
        raise ValueError("All Markov orders must be between 1 and 7.")


def run_experiment(
    dataset: str, experiment_method: str, markov_order: int
) -> None:
    command = [
        sys.executable,
        str(MAIN_PATH),
        "--data-set", dataset,
        "--experiment-method", experiment_method,
        "--error-threshold", f"{ERROR_THRESHOLD:.2f}",
        "--markov-order", str(markov_order),
        "--router-label-oof-folds", str(ROUTER_LABEL_OOF_FOLDS),
    ]
    subprocess.run(command, cwd=PROJECT_DIR, check=True)
    validate_generated_summary(dataset, experiment_method, markov_order)


def expected_summary_path(
    dataset: str, experiment_method: str, markov_order: int
) -> Path:
    dataset_name = Path(dataset).stem
    result_dir = PROJECT_DIR / "results" / dataset_name / experiment_method
    if experiment_method == "proposed":
        filename = (
            f"summary_{dataset_name}_proposed_local_n{markov_order}_"
            f"{ERROR_THRESHOLD:.2f}.csv"
        )
    elif experiment_method == "proposed_case_wide":
        filename = (
            f"summary_{dataset_name}_proposed_case_wide_n{markov_order}_"
            f"{ERROR_THRESHOLD:.2f}.csv"
        )
    else:
        filename = f"summary_{dataset_name}_single_pm_n{markov_order}.csv"
    return result_dir / filename


def validate_generated_summary(
    dataset: str, experiment_method: str, markov_order: int
) -> None:
    """Verify that main.py wrote OOF metadata and all evaluation metrics."""
    summary_path = expected_summary_path(
        dataset, experiment_method, markov_order
    )
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Expected summary CSV was not generated: {summary_path}"
        )

    with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        missing_columns = [
            column
            for column in REQUIRED_EVALUATION_COLUMNS
            if column not in fieldnames
        ]
        if missing_columns:
            raise RuntimeError(
                f"Missing evaluation columns in {summary_path}: "
                f"{missing_columns}"
            )
        rows = list(reader)

    summary_row = next(
        (row for row in rows if row.get("fold") == "mean_total"), None
    )
    if summary_row is None:
        raise RuntimeError(
            f"mean_total row was not found in {summary_path}"
        )
    empty_metrics = [
        column
        for column in REQUIRED_EVALUATION_COLUMNS
        if summary_row.get(column, "").strip() == ""
    ]
    if empty_metrics:
        raise RuntimeError(
            f"Empty evaluation metrics in {summary_path}: {empty_metrics}"
        )

    if experiment_method in {"proposed", "proposed_case_wide"}:
        recorded_folds = summary_row.get("router_label_oof_folds", "")
        try:
            recorded_folds = int(float(recorded_folds))
        except ValueError as exc:
            raise RuntimeError(
                "router_label_oof_folds is missing or invalid in "
                f"{summary_path}: {recorded_folds!r}"
            ) from exc
        if recorded_folds != ROUTER_LABEL_OOF_FOLDS:
            raise RuntimeError(
                "Unexpected router-label OOF setting in "
                f"{summary_path}: expected={ROUTER_LABEL_OOF_FOLDS}, "
                f"actual={recorded_folds}"
            )

    print(f"Validated summary metrics: {summary_path}", flush=True)


def main() -> None:
    options = parse_args()
    experiment_method = options.method
    validate_inputs(experiment_method)
    total = len(DATASETS) * len(MARKOV_ORDERS)
    completed = 0

    print(f"Starting {total} {experiment_method} experiments.")
    print(f"Fixed error_threshold = {ERROR_THRESHOLD:.2f}")
    print(f"Router-label OOF folds = {ROUTER_LABEL_OOF_FOLDS}")
    print(f"Sweeping markov_order = {MARKOV_ORDERS}")
    print(f"Python: {sys.executable}")

    for dataset in DATASETS:
        for markov_order in MARKOV_ORDERS:
            completed += 1
            print("\n" + "=" * 80, flush=True)
            print(
                f"Experiment {completed}/{total}: dataset={dataset}, "
                f"method={experiment_method}, "
                f"markov_order={markov_order}, "
                f"error_threshold={ERROR_THRESHOLD:.2f}",
                flush=True,
            )
            print("=" * 80, flush=True)
            run_experiment(dataset, experiment_method, markov_order)

    print(f"\nAll {total} experiments completed successfully.")
    print(f"Results directory: {PROJECT_DIR / 'results'}")


if __name__ == "__main__":
    main()
