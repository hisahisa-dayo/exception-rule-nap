"""Sweep the proposed method's error threshold from 0.1 to 0.9.

Run from the project directory with::

    python main_loop_err.py

The Markov order is fixed at 3. All other experiment behavior, including
10-fold cross-validation and metric calculation, is delegated to main.py.
"""

from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path


# Experiment configuration -------------------------------------------------
EXPERIMENT_METHOD = "proposed"
MARKOV_ORDER = 3
ERROR_THRESHOLDS = tuple(value / 10 for value in range(1, 10))
ROUTER_LABEL_OOF_FOLDS = 5

# Keep this list aligned with main_loop.py.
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

# Metrics produced by main.py for every fold and for the mean_total row.
REQUIRED_EVALUATION_COLUMNS = (
    "method_acc",
    "precision",
    "recall",
    "f1",
    "precision_macro",
    "recall_macro",
    "f1_macro",
)

# Proposed-method diagnostics that must also be present in the result.
REQUIRED_PROPOSED_COLUMNS = (
    "num_rules",
    "num_sub_models",
    "routed_events",
    "markov_order",
    "router_label_oof_folds",
)
# -------------------------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
MAIN_PATH = PROJECT_DIR / "main.py"
DATA_DIR = PROJECT_DIR / "data"


def validate_inputs() -> None:
    """Check the fixed sweep configuration before starting a long run."""
    if not MAIN_PATH.is_file():
        raise FileNotFoundError(f"main.py was not found: {MAIN_PATH}")

    missing = [name for name in DATASETS if not (DATA_DIR / name).is_file()]
    if missing:
        missing_text = "\n".join(f"  - {name}" for name in missing)
        raise FileNotFoundError(
            "The following dataset files were not found:\n" + missing_text
        )

    if not 1 <= MARKOV_ORDER <= 7:
        raise ValueError("MARKOV_ORDER must be between 1 and 7.")
    if ROUTER_LABEL_OOF_FOLDS < 2:
        raise ValueError("ROUTER_LABEL_OOF_FOLDS must be at least 2.")
    if any(not 0.0 <= threshold <= 1.0 for threshold in ERROR_THRESHOLDS):
        raise ValueError("Every error threshold must be between 0.0 and 1.0.")


def expected_summary_path(dataset: str, error_threshold: float) -> Path:
    dataset_name = Path(dataset).stem
    filename = (
        f"summary_{dataset_name}_proposed_local_n{MARKOV_ORDER}_"
        f"{error_threshold:.2f}.csv"
    )
    return (
        PROJECT_DIR
        / "results"
        / dataset_name
        / EXPERIMENT_METHOD
        / filename
    )


def run_experiment(dataset: str, error_threshold: float) -> None:
    """Run one dataset/threshold combination through the unchanged main.py."""
    command = [
        sys.executable,
        str(MAIN_PATH),
        "--data-set",
        dataset,
        "--experiment-method",
        EXPERIMENT_METHOD,
        "--error-threshold",
        f"{error_threshold:.2f}",
        "--markov-order",
        str(MARKOV_ORDER),
        "--router-label-oof-folds",
        str(ROUTER_LABEL_OOF_FOLDS),
    ]
    subprocess.run(command, cwd=PROJECT_DIR, check=True)
    validate_generated_summary(dataset, error_threshold)


def validate_generated_summary(
    dataset: str, error_threshold: float
) -> None:
    """Verify 10 folds, metrics, and proposed-method diagnostics."""
    summary_path = expected_summary_path(dataset, error_threshold)
    if not summary_path.is_file():
        raise FileNotFoundError(
            f"Expected summary CSV was not generated: {summary_path}"
        )

    with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or ())
        required_columns = (
            *REQUIRED_EVALUATION_COLUMNS,
            *REQUIRED_PROPOSED_COLUMNS,
        )
        missing_columns = [
            column for column in required_columns if column not in fieldnames
        ]
        if missing_columns:
            raise RuntimeError(
                f"Missing result columns in {summary_path}: "
                f"{missing_columns}"
            )
        rows = list(reader)

    fold_rows = [row for row in rows if row.get("fold", "").isdigit()]
    fold_numbers = sorted(int(row["fold"]) for row in fold_rows)
    if fold_numbers != list(range(1, 11)):
        raise RuntimeError(
            f"Expected folds 1-10 in {summary_path}, found {fold_numbers}"
        )

    summary_row = next(
        (row for row in rows if row.get("fold") == "mean_total"), None
    )
    if summary_row is None:
        raise RuntimeError(
            f"mean_total row was not found in {summary_path}"
        )

    rows_to_check = [*fold_rows, summary_row]
    empty_metrics = []
    for row in rows_to_check:
        for column in REQUIRED_EVALUATION_COLUMNS:
            if row.get(column, "").strip() == "":
                empty_metrics.append(f"fold={row.get('fold')}:{column}")
    if empty_metrics:
        raise RuntimeError(
            f"Empty evaluation metrics in {summary_path}: {empty_metrics}"
        )

    try:
        recorded_order = int(float(summary_row["markov_order"]))
        recorded_oof_folds = int(
            float(summary_row["router_label_oof_folds"])
        )
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid Markov/OOF metadata in {summary_path}"
        ) from exc

    if recorded_order != MARKOV_ORDER:
        raise RuntimeError(
            f"Unexpected markov_order in {summary_path}: "
            f"expected={MARKOV_ORDER}, actual={recorded_order}"
        )
    if recorded_oof_folds != ROUTER_LABEL_OOF_FOLDS:
        raise RuntimeError(
            f"Unexpected router-label OOF folds in {summary_path}: "
            f"expected={ROUTER_LABEL_OOF_FOLDS}, "
            f"actual={recorded_oof_folds}"
        )

    print(f"Validated summary: {summary_path}", flush=True)


def main() -> None:
    validate_inputs()
    total = len(DATASETS) * len(ERROR_THRESHOLDS)
    completed = 0

    print(f"Starting {total} proposed-method experiments.")
    print(f"Fixed markov_order = {MARKOV_ORDER}")
    print(f"Router-label OOF folds = {ROUTER_LABEL_OOF_FOLDS}")
    print(
        "Sweeping error_threshold = "
        + ", ".join(f"{value:.1f}" for value in ERROR_THRESHOLDS)
    )
    print("Outer cross-validation folds = 10 (main.py setting)")
    print(f"Python: {sys.executable}")

    for dataset in DATASETS:
        for error_threshold in ERROR_THRESHOLDS:
            completed += 1
            print("\n" + "=" * 80, flush=True)
            print(
                f"Experiment {completed}/{total}: dataset={dataset}, "
                f"method={EXPERIMENT_METHOD}, "
                f"markov_order={MARKOV_ORDER}, "
                f"error_threshold={error_threshold:.2f}",
                flush=True,
            )
            print("=" * 80, flush=True)
            run_experiment(dataset, error_threshold)

    print(f"\nAll {total} experiments completed successfully.")
    print(f"Results directory: {PROJECT_DIR / 'results'}")


if __name__ == "__main__":
    main()
