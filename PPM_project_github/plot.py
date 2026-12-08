"""Plot accuracy sensitivity to theta_err and Markov order.

Run:
    python plot.py

Outputs three PDFs containing nine datasets in the paper's order (3 x 3).
BPI2013 Closed is excluded from these figures.
1. Markov order n=3, while theta_err varies from 0.1 to 0.9.
2. theta_err=0.50, while Markov order n varies from 1 to 7.
3. Mean exception-rule count and sub-process usage rate while theta_err varies.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter, MultipleLocator
except ImportError as exc:
    raise ImportError(
        "plot.py requires matplotlib. Install it with "
        "'python -m pip install matplotlib'."
    ) from exc


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
OUTPUT_DIR = ROOT / "figures"

FIXED_MARKOV_ORDER = 3
FIXED_ERROR_THRESHOLD = 0.50
ERROR_THRESHOLDS = tuple(round(i / 10, 1) for i in range(1, 10))
MARKOV_ORDERS = tuple(range(1, 8))

# Same order as the result tables in the paper, excluding BPI2013 Closed.
DATASETS = (
    ("BPIC2012", "BPIC12"),
    ("BPIC2017", "BPIC17"),
    ("BPIC2020_PTC", "BPIC20PC"),
    ("BPIC2020_RFP", "BPIC20RP"),
    ("Helpdesk", "Helpdesk"),
    ("Hospital", "Hospital"),
    ("Road", "Road"),
    ("receipt", "Receipt"),
    ("sepsis", "Sepsis"),
)


def find_result(dataset_dir: str, markov_order: int, threshold: float) -> Path:
    """Find one proposed-method result without depending on name casing."""
    folder = RESULTS_DIR / dataset_dir / "proposed"
    suffix = f"_proposed_local_n{markov_order}_{threshold:.2f}.csv".lower()
    matches = [
        path for path in folder.glob("*.csv")
        if path.name.lower().endswith(suffix)
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one result matching '*{suffix}' in {folder}, "
            f"but found {len(matches)}. Run main_loop.py or "
            "main_loop_err.py for the missing condition first."
        )
    return matches[0]


def read_accuracy(path: Path) -> float:
    """Read aggregate next-activity accuracy on a 0--1 scale."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    row = next((item for item in rows if item.get("fold") == "mean_total"), None)
    if row is None:
        raise ValueError(f"mean_total row was not found in {path}")
    for column in ("method_acc", "hybrid_acc", "improved_acc"):
        value = row.get(column)
        if value not in (None, ""):
            return float(value) / 100.0
    raise ValueError(f"No aggregate accuracy column was found in {path}")


def read_rule_and_usage(path: Path) -> tuple[float, float]:
    """Return mean rule count and routed-event percentage across 10 folds."""
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    row = next((item for item in rows if item.get("fold") == "mean_total"), None)
    if row is None:
        raise ValueError(f"mean_total row was not found in {path}")
    required = ("num_rules", "routed_events", "test_events")
    missing = [column for column in required if row.get(column) in (None, "")]
    if missing:
        raise ValueError(f"Missing {', '.join(missing)} in {path}")
    rules = float(row["num_rules"])
    test_events = float(row["test_events"])
    if test_events <= 0:
        raise ValueError(f"test_events must be positive in {path}")
    usage_percent = float(row["routed_events"]) / test_events * 100.0
    return rules, usage_percent


def load_theta_values() -> dict[str, list[float]]:
    return {
        dataset_dir: [
            read_accuracy(find_result(dataset_dir, FIXED_MARKOV_ORDER, theta))
            for theta in ERROR_THRESHOLDS
        ]
        for dataset_dir, _ in DATASETS
    }


def load_order_values() -> dict[str, list[float]]:
    return {
        dataset_dir: [
            read_accuracy(
                find_result(dataset_dir, order, FIXED_ERROR_THRESHOLD)
            )
            for order in MARKOV_ORDERS
        ]
        for dataset_dir, _ in DATASETS
    }


def load_rule_usage_values() -> dict[str, dict[str, list[float]]]:
    values = {}
    for dataset_dir, _ in DATASETS:
        pairs = [
            read_rule_and_usage(
                find_result(dataset_dir, FIXED_MARKOV_ORDER, theta)
            )
            for theta in ERROR_THRESHOLDS
        ]
        values[dataset_dir] = {
            "rules": [pair[0] for pair in pairs],
            "usage": [pair[1] for pair in pairs],
        }
    return values


def accuracy_axis_limits(
    values: dict[str, list[float]],
) -> tuple[float, float]:
    """Return one common accuracy range for all nine datasets."""
    accuracies = [value for series in values.values() for value in series]
    lower = max(0.0, math.floor((min(accuracies) - 0.01) / 0.05) * 0.05)
    upper = min(1.0, math.ceil((max(accuracies) + 0.01) / 0.05) * 0.05)
    if upper - lower < 0.10:
        center = (upper + lower) / 2
        lower = max(0.0, center - 0.05)
        upper = min(1.0, center + 0.05)
    return lower, upper


def set_accuracy_axis(axis, lower: float, upper: float) -> None:
    """Apply a shared accuracy range in 0.05 increments."""
    axis.set_ylim(lower, upper)
    axis.yaxis.set_major_locator(MultipleLocator(0.05))
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))


def create_figure(
    values: dict[str, list[float]],
    x_values: tuple,
    x_label: str,
    output_name: str,
) -> Path:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.titlesize": 16,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
    })
    figure, axes = plt.subplots(3, 3, figsize=(11.8, 10.0), squeeze=False)
    accuracy_min, accuracy_max = accuracy_axis_limits(values)

    for axis, (dataset_dir, display_name) in zip(axes.flat, DATASETS):
        accuracies = values[dataset_dir]
        axis.plot(
            x_values,
            accuracies,
            color="#1f77b4",
            marker="o",
            markersize=5.8,
            linewidth=2.1,
        )
        axis.set_title(display_name, pad=8)
        axis.set_xticks(x_values)
        set_accuracy_axis(axis, accuracy_min, accuracy_max)
        axis.grid(True, color="#d9d9d9", linestyle="--", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(direction="in", length=4, width=0.9)
        for spine in axis.spines.values():
            spine.set_linewidth(1.0)

    figure.supylabel("Accuracy", fontsize=18, x=0.012)
    figure.supxlabel(x_label, fontsize=18, y=0.018)
    top_margin = 0.72 if output_name.startswith("accuracy_markov_order") else 0.82
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.095,
        top=top_margin,
        wspace=0.24,
        hspace=0.36,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / output_name
    # Keep the fixed canvas instead of using a tight bounding box. Some PDF
    # backends otherwise clip the first-row titles after axis unification.
    figure.savefig(output_path)
    plt.close(figure)
    return output_path


def create_rule_usage_figure(
    values: dict[str, dict[str, list[float]]]
) -> Path:
    """Overlay rule count (line) and sub-process usage (bars)."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.titlesize": 16,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })
    figure, axes = plt.subplots(3, 3, figsize=(11.8, 10.0), squeeze=False)
    line_handle = None
    bar_handle = None
    max_usage = max(
        max(dataset_values["usage"])
        for dataset_values in values.values()
    )
    max_rules = max(
        max(dataset_values["rules"])
        for dataset_values in values.values()
    )
    # Use one common percentage scale for all datasets. For the current
    # results, the maximum is about 72.4%, giving a shared range of 0--80%.
    usage_axis_max = max(10.0, math.ceil(max_usage / 10.0) * 10.0)
    rule_axis_max = max(10.0, math.ceil(max_rules / 10.0) * 10.0)

    for axis, (dataset_dir, display_name) in zip(axes.flat, DATASETS):
        twin = axis.twinx()
        rules = values[dataset_dir]["rules"]
        usage = values[dataset_dir]["usage"]

        bars = twin.bar(
            ERROR_THRESHOLDS,
            usage,
            width=0.065,
            color="#1f77b4",
            alpha=0.30,
            edgecolor="#1f77b4",
            linewidth=0.8,
            label="Sub-process usage rate",
            zorder=1,
        )
        line, = axis.plot(
            ERROR_THRESHOLDS,
            rules,
            color="#d62728",
            marker="o",
            markersize=5.5,
            linewidth=2.1,
            label="Number of exception rules",
            zorder=3,
        )
        line_handle = line
        bar_handle = bars[0]

        axis.set_title(display_name, pad=8)
        axis.set_xlim(0.05, 0.95)
        axis.set_xticks(ERROR_THRESHOLDS)
        axis.set_ylim(0, rule_axis_max)
        twin.set_ylim(0, usage_axis_max)
        axis.yaxis.set_major_formatter(FormatStrFormatter("%.0f"))
        twin.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        axis.tick_params(axis="y", colors="#d62728", direction="in")
        twin.tick_params(axis="y", colors="#1f77b4", direction="in")
        axis.tick_params(axis="x", direction="in", length=4, width=0.9)
        axis.grid(True, axis="both", color="#d9d9d9", linestyle="--", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.patch.set_visible(False)
        for spine in axis.spines.values():
            spine.set_linewidth(1.0)
        twin.spines["right"].set_color("#1f77b4")
        twin.spines["left"].set_color("#d62728")

    figure.legend(
        [line_handle, bar_handle],
        ["Number of exception rules", "Sub-process usage rate"],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        ncol=2,
        frameon=False,
        fontsize=13,
    )
    figure.text(
        0.008, 0.50, "Number of exception rules",
        va="center", rotation="vertical", fontsize=17, color="#d62728",
    )
    figure.text(
        0.996, 0.50, "Sub-process usage rate (%)",
        va="center", ha="right", rotation=-90, fontsize=17, color="#1f77b4",
    )
    figure.supxlabel(
        rf"Error threshold $\theta_{{\mathrm{{err}}}}$ "
        rf"($n={FIXED_MARKOV_ORDER}$)",
        fontsize=18,
        y=0.018,
    )
    figure.subplots_adjust(
        left=0.080,
        right=0.925,
        bottom=0.095,
        top=0.88,
        wspace=0.42,
        hspace=0.38,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = (
        OUTPUT_DIR /
        f"exception_rules_subprocess_usage_theta_err_n{FIXED_MARKOV_ORDER}.pdf"
    )
    figure.savefig(output_path)
    plt.close(figure)
    return output_path


def print_values(
    heading: str,
    x_values: tuple,
    values: dict[str, list[float]],
) -> None:
    print(f"\n{heading}")
    for dataset_dir, display_name in DATASETS:
        pairs = ", ".join(
            f"{x}={accuracy:.4f}"
            for x, accuracy in zip(x_values, values[dataset_dir])
        )
        print(f"{display_name}: {pairs}")


def main() -> None:
    theta_values = load_theta_values()
    order_values = load_order_values()
    rule_usage_values = load_rule_usage_values()

    theta_pdf = create_figure(
        theta_values,
        ERROR_THRESHOLDS,
        rf"Error threshold $\theta_{{\mathrm{{err}}}}$ "
        rf"($n={FIXED_MARKOV_ORDER}$)",
        f"accuracy_theta_err_n{FIXED_MARKOV_ORDER}.pdf",
    )
    order_pdf = create_figure(
        order_values,
        MARKOV_ORDERS,
        rf"Markov order $n$ "
        rf"($\theta_{{\mathrm{{err}}}}={FIXED_ERROR_THRESHOLD:.2f}$)",
        f"accuracy_markov_order_theta_err_{FIXED_ERROR_THRESHOLD:.2f}.pdf",
    )
    rule_usage_pdf = create_rule_usage_figure(rule_usage_values)

    print_values(
        f"theta_err sensitivity (n={FIXED_MARKOV_ORDER})",
        ERROR_THRESHOLDS,
        theta_values,
    )
    print_values(
        f"Markov-order sensitivity (theta_err={FIXED_ERROR_THRESHOLD:.2f})",
        MARKOV_ORDERS,
        order_values,
    )
    print(f"\nRule count and sub-process usage (n={FIXED_MARKOV_ORDER})")
    for dataset_dir, display_name in DATASETS:
        rules = rule_usage_values[dataset_dir]["rules"]
        usage = rule_usage_values[dataset_dir]["usage"]
        pairs = ", ".join(
            f"{theta:.1f}=({rule_count:.1f} rules, {rate:.2f}%)"
            for theta, rule_count, rate in zip(ERROR_THRESHOLDS, rules, usage)
        )
        print(f"{display_name}: {pairs}")
    print(f"\nSaved: {theta_pdf}")
    print(f"Saved: {order_pdf}")
    print(f"Saved: {rule_usage_pdf}")


if __name__ == "__main__":
    main()
