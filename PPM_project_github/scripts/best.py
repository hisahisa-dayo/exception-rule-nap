"""Activity-only BEST baseline for next-activity prediction.

This is an independent implementation of Algorithms 1--3 from the BEST
paper.  It deliberately uses only activities so that no event attributes
from a test fold can leak into training.
"""

import math
import time
from collections import Counter, defaultdict

import numpy as np

from pm_evaluator import calculate_classification_metrics


START_TOKEN = "__BEST_START__"
END_TOKEN = "__BEST_END__"
NO_PREDICTION = "__BEST_NO_PREDICTION__"
SUPPORTED_SELECTION_METHODS = {"PROB_LEN_DIST"}


def _validate_pattern_size(value, name):
    value = int(value)
    if value < 3 or value % 2 == 0:
        raise ValueError(f"{name} must be an odd integer of at least 3: {value}")
    return value


def _padded_pattern(trace, center_index, radius):
    values = []
    for index in range(center_index - radius, center_index + radius + 1):
        if index < 0:
            values.append(START_TOKEN)
        elif index >= len(trace):
            values.append(END_TOKEN)
        else:
            values.append(trace[index])
    return tuple(values)


def _observed_context(prefix, radius):
    required = radius + 1
    context = list(prefix[-required:])
    if len(context) < required:
        context = [START_TOKEN] * (required - len(context)) + context
    return tuple(context)


class BestNextActivityModel:
    """Process-stage BEST trees specialized to next-activity prediction."""

    def __init__(
        self,
        max_pattern_size_train=3,
        max_pattern_size_eval=3,
        process_stage_width_percentage=0.10,
        min_freq=0.0001,
        selection_method="PROB_LEN_DIST",
        random_state=42,
    ):
        self.max_pattern_size_train = _validate_pattern_size(
            max_pattern_size_train, "max_pattern_size_train"
        )
        self.max_pattern_size_eval = _validate_pattern_size(
            max_pattern_size_eval, "max_pattern_size_eval"
        )
        if self.max_pattern_size_eval > self.max_pattern_size_train:
            raise ValueError(
                "max_pattern_size_eval cannot exceed max_pattern_size_train"
            )
        if not 0.0 < float(process_stage_width_percentage) <= 1.0:
            raise ValueError(
                "process_stage_width_percentage must be in (0, 1]: "
                f"{process_stage_width_percentage}"
            )
        if not 0.0 <= float(min_freq) < 1.0:
            raise ValueError(f"min_freq must be in [0, 1): {min_freq}")
        selection_method = str(selection_method).upper()
        if selection_method not in SUPPORTED_SELECTION_METHODS:
            raise ValueError(
                f"Unsupported BEST selection method: {selection_method}. "
                f"Expected one of {sorted(SUPPORTED_SELECTION_METHODS)}"
            )

        self.process_stage_width_percentage = float(
            process_stage_width_percentage
        )
        self.min_freq = float(min_freq)
        self.selection_method = selection_method
        self.random_state = int(random_state)
        self.stage_width = 1
        self.num_stages = 1
        self.num_patterns = 0
        self._candidate_index = []

    def fit(self, traces):
        traces = [list(trace) for trace in traces if len(trace) >= 2]
        if not traces:
            raise ValueError("BEST requires at least one training trace of length 2")

        maximum_trace_length = max(len(trace) for trace in traces)
        self.stage_width = max(
            1,
            int(math.ceil(
                maximum_trace_length * self.process_stage_width_percentage
            )),
        )
        self.num_stages = max(
            1, int(math.ceil(maximum_trace_length / self.stage_width))
        )

        # One pattern tree is learned for each process stage.  Only centers
        # with an observed next activity are used because the surrounding
        # project evaluates NAP without an explicit end-of-case class.
        counts = [defaultdict(Counter) for _ in range(self.num_stages)]
        for trace in traces:
            for center_index in range(len(trace) - 1):
                stage = min(center_index // self.stage_width, self.num_stages - 1)
                for size in range(1, self.max_pattern_size_train + 1, 2):
                    radius = (size - 1) // 2
                    counts[stage][size][
                        _padded_pattern(trace, center_index, radius)
                    ] += 1

        self._candidate_index = []
        self.num_patterns = 0
        for stage_counts in counts:
            kept = {}
            for size in range(1, self.max_pattern_size_train + 1, 2):
                level_counts = stage_counts.get(size, Counter())
                level_total = sum(level_counts.values())
                for pattern, count in level_counts.items():
                    global_probability = (
                        count / level_total if level_total else 0.0
                    )
                    if global_probability < self.min_freq:
                        continue
                    if size == 1:
                        parent_count = level_total
                    else:
                        parent = pattern[1:-1]
                        if parent not in kept:
                            continue
                        parent_count = stage_counts[size - 2][parent]
                    if parent_count <= 0:
                        continue
                    kept[pattern] = {
                        "pattern": pattern,
                        "size": size,
                        "local_probability": count / parent_count,
                        "global_probability": global_probability,
                    }

            index = defaultdict(list)
            for pattern, candidate in kept.items():
                if candidate["size"] < 3:
                    continue
                radius = (candidate["size"] - 1) // 2
                observed = pattern[:radius + 1]
                predicted_activity = pattern[radius + 1]
                # END can occur only beyond the first future position for the
                # NAP training centers above, but guard it explicitly.
                if predicted_activity == END_TOKEN:
                    continue
                enriched = dict(candidate)
                enriched["predicted_activity"] = predicted_activity
                index[observed].append(enriched)
            self._candidate_index.append(index)
            self.num_patterns += len(kept)
        return self

    @staticmethod
    def _candidate_rank(candidate):
        # Minimum local BED is equivalent to maximum conditional probability.
        # PROB_LEN_DIST then prefers longer patterns and smaller global BED;
        # within one level the latter is equivalent to higher global frequency.
        return (
            candidate["local_probability"],
            candidate["size"],
            candidate["global_probability"],
        )

    def _select_in_stage(self, prefix, stage):
        candidates = []
        stage_index = self._candidate_index[stage]
        for size in range(3, self.max_pattern_size_eval + 1, 2):
            radius = (size - 1) // 2
            candidates.extend(stage_index.get(_observed_context(prefix, radius), ()))
        if not candidates:
            return None

        best_rank = max(self._candidate_rank(candidate) for candidate in candidates)
        tied = [
            candidate for candidate in candidates
            if self._candidate_rank(candidate) == best_rank
        ]
        return tied

    def predict_prefix(self, prefix, rng):
        if not prefix:
            return NO_PREDICTION
        center_index = len(prefix) - 1
        home_stage = min(center_index // self.stage_width, self.num_stages - 1)

        for distance in range(self.num_stages):
            stages = []
            left = home_stage - distance
            right = home_stage + distance
            if 0 <= left < self.num_stages:
                stages.append(left)
            if right != left and 0 <= right < self.num_stages:
                stages.append(right)

            candidates = []
            for stage in stages:
                selected = self._select_in_stage(prefix, stage)
                if selected:
                    candidates.extend(selected)
            if candidates:
                best_rank = max(
                    self._candidate_rank(candidate) for candidate in candidates
                )
                tied = [
                    candidate for candidate in candidates
                    if self._candidate_rank(candidate) == best_rank
                ]
                # The paper resolves the final tie randomly. Sorting first and
                # using a fixed fold seed makes that operation reproducible.
                tied.sort(key=lambda item: str(item["predicted_activity"]))
                return tied[int(rng.integers(len(tied)))]["predicted_activity"]
        return NO_PREDICTION

    def predict_traces(self, traces):
        rng = np.random.default_rng(self.random_state)
        y_true = []
        y_pred = []
        for trace in traces:
            for step_index in range(1, len(trace)):
                prefix = trace[:step_index]
                y_true.append(trace[step_index])
                y_pred.append(self.predict_prefix(prefix, rng))
        return y_true, y_pred


def run_best_fold(args, train_data_with_ids, test_data_with_ids):
    """Fit and evaluate BEST for one existing case-level outer fold."""
    model = BestNextActivityModel(
        max_pattern_size_train=args.best_max_pattern_size_train,
        max_pattern_size_eval=args.best_max_pattern_size_eval,
        process_stage_width_percentage=(
            args.best_process_stage_width_percentage
        ),
        min_freq=args.best_min_freq,
        selection_method=args.best_selection_method,
        random_state=args.random_state,
    )

    offline_started = time.perf_counter()
    model.fit([trace for _, trace in train_data_with_ids])
    offline_seconds = time.perf_counter() - offline_started

    online_started = time.perf_counter()
    y_true, y_pred = model.predict_traces(
        [trace for _, trace in test_data_with_ids]
    )
    online_seconds = time.perf_counter() - online_started

    correct = sum(actual == predicted for actual, predicted in zip(y_true, y_pred))
    test_events = len(y_true)
    accuracy = correct * 100.0 / test_events if test_events else 0.0
    metrics = calculate_classification_metrics(y_true, y_pred)
    return {
        "test_events": test_events,
        "correct": correct,
        "accuracy": accuracy,
        **metrics,
        "offline_seconds": offline_seconds,
        "online_seconds": online_seconds,
        "online_ms_per_event": (
            online_seconds * 1000.0 / test_events if test_events else 0.0
        ),
        "num_stages": model.num_stages,
        "stage_width_events": model.stage_width,
        "num_patterns": model.num_patterns,
        "no_prediction_events": sum(
            predicted == NO_PREDICTION for predicted in y_pred
        ),
    }
