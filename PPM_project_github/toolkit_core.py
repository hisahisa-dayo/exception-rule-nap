"""Core training and visualization logic for the local PPM toolkit.

The toolkit deliberately uses a simple, inspectable implementation of the
paper's method: an n-th order Markov main model, out-of-fold correctness
labels, per-activity decision trees, and rule-local subprocess models.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier, _tree


@dataclass
class MarkovModel:
    order: int
    counts: dict[tuple[str, ...], Counter] = field(default_factory=dict)

    @classmethod
    def build(cls, points: pd.DataFrame, order: int) -> "MarkovModel":
        counts: dict[tuple[str, ...], Counter] = defaultdict(Counter)
        for row in points.itertuples(index=False):
            state = tuple(row.state)
            counts[state][str(row.ground_truth)] += 1
        return cls(order=order, counts=dict(counts))

    def has_state(self, state: tuple[str, ...]) -> bool:
        return tuple(state[-self.order :]) in self.counts

    def predict(
        self, state: tuple[str, ...], allow_backoff: bool = True
    ) -> tuple[str, float, tuple[str, ...] | None]:
        state = tuple(state[-self.order :])
        lengths = range(len(state), 0, -1) if allow_backoff else [len(state)]
        for length in lengths:
            candidate = state[-length:]
            activity_counts = self.counts.get(candidate)
            if not activity_counts:
                continue
            total = sum(activity_counts.values())
            activity, count = sorted(
                activity_counts.items(), key=lambda item: (-item[1], item[0])
            )[0]
            return activity, count / total, candidate
        return "", 0.0, None

    def edge_counts(self) -> Counter:
        edges = Counter()
        for state, next_counts in self.counts.items():
            if not state:
                continue
            source = state[-1]
            for target, count in next_counts.items():
                edges[(source, target)] += int(count)
        return edges


@dataclass
class TreeEncoder:
    raw_columns: list[str]
    categorical_columns: list[str]
    frequent_values: dict[str, set[str]]
    encoded_columns: list[str]
    feature_to_attribute: dict[str, str]

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        raw = frame.reindex(columns=self.raw_columns).copy()
        for column in self.categorical_columns:
            values = raw[column].fillna("__MISSING__").astype(str)
            raw[column] = values.where(
                values.isin(self.frequent_values[column]), "OTHER"
            )
        encoded = pd.get_dummies(raw, drop_first=True).fillna(0)
        return encoded.reindex(columns=self.encoded_columns, fill_value=0)


@dataclass
class Router:
    activity: str
    classifier: DecisionTreeClassifier
    encoder: TreeEncoder
    selected_leaf_to_rule: dict[int, int] = field(default_factory=dict)


@dataclass
class ExceptionRule:
    rule_id: int
    activity: str
    leaf_id: int
    conditions: list[str]
    error_rate: float
    support: int
    error_count: int
    attribute_importance: dict[str, float]

    @property
    def text(self) -> str:
        return " AND ".join(self.conditions) if self.conditions else "ALL DATA"


@dataclass
class ToolkitResult:
    dataset: str
    train_cases: int
    test_cases: int
    train_points: int
    test_points: int
    order: int
    error_threshold: float
    main_model: MarkovModel
    subprocess_models: dict[int, MarkovModel]
    rules: list[ExceptionRule]
    routers: dict[str, Router]
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    training_log: pd.DataFrame


META_COLUMNS = {
    "case",
    "event",
    "time",
    "_position",
    "_state",
    "_ground_truth",
}


def load_event_log(path: str | Path) -> pd.DataFrame:
    # Some public event logs use the literal string "NAN" as a valid case ID
    # (e.g., Hospital Billing and Sepsis).  Pandas treats that token as a
    # missing value by default, which later makes PM4Py reject the log.  Keep
    # textual NA-like tokens intact and only regard genuinely empty CSV cells
    # as missing values.
    frame = pd.read_csv(path, keep_default_na=False)
    frame = frame.replace(r"^\s*$", np.nan, regex=True)
    required = {"case", "event", "time"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Required columns are missing: {sorted(missing)}")
    frame = frame.copy()
    missing_required = frame[list(required)].isna().any(axis=1)
    if missing_required.any():
        count = int(missing_required.sum())
        raise ValueError(
            f"{count} row(s) have an empty case, event, or time value. "
            "Please correct the CSV before analysis."
        )
    frame["case"] = frame["case"].astype(str)
    frame["event"] = frame["event"].astype(str)
    frame["_row_order"] = np.arange(len(frame))
    # Stable original row order is safer for logs whose timestamp column is a
    # duration-like string rather than a globally sortable datetime.
    frame = frame.sort_values(["case", "_row_order"], kind="stable")
    frame["_position"] = frame.groupby("case").cumcount()
    return frame.reset_index(drop=True)


def split_case_ids(
    frame: pd.DataFrame, test_ratio: float, random_state: int
) -> tuple[list[str], list[str]]:
    case_ids = frame["case"].drop_duplicates().to_numpy(copy=True)
    rng = np.random.default_rng(random_state)
    rng.shuffle(case_ids)
    split_at = max(1, int(round(len(case_ids) * (1.0 - test_ratio))))
    split_at = min(split_at, len(case_ids) - 1)
    return case_ids[:split_at].tolist(), case_ids[split_at:].tolist()


def prediction_points(frame: pd.DataFrame, order: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    attribute_columns = [
        column
        for column in frame.columns
        if column not in {"_row_order", "_position"}
    ]
    for case_id, case_frame in frame.groupby("case", sort=False):
        case_frame = case_frame.sort_values("_position", kind="stable")
        events = case_frame["event"].astype(str).tolist()
        records = case_frame.to_dict("records")
        for position in range(len(events) - 1):
            start = max(0, position - order + 1)
            record = {
                column: records[position].get(column)
                for column in attribute_columns
            }
            record.update(
                {
                    "case_id": str(case_id),
                    "position": position,
                    "current_activity": events[position],
                    "state": tuple(events[start : position + 1]),
                    "ground_truth": events[position + 1],
                }
            )
            rows.append(record)
    return pd.DataFrame(rows)


def _oof_labels(
    train_log: pd.DataFrame, order: int, folds: int, random_state: int
) -> pd.DataFrame:
    case_ids = train_log["case"].drop_duplicates().to_numpy(copy=True)
    if len(case_ids) < 2:
        raise ValueError("At least two training cases are required.")
    folds = max(2, min(int(folds), len(case_ids)))
    rng = np.random.default_rng(random_state)
    rng.shuffle(case_ids)
    fold_ids = np.array_split(case_ids, folds)
    labelled_parts = []
    for validation_ids in fold_ids:
        validation_set = set(map(str, validation_ids))
        build_log = train_log[~train_log["case"].isin(validation_set)]
        validation_log = train_log[train_log["case"].isin(validation_set)]
        build_points = prediction_points(build_log, order)
        validation_points = prediction_points(validation_log, order)
        model = MarkovModel.build(build_points, order)
        predictions = [model.predict(state)[0] for state in validation_points["state"]]
        validation_points = validation_points.copy()
        validation_points["prediction"] = predictions
        validation_points["is_correct"] = (
            validation_points["prediction"]
            == validation_points["ground_truth"].astype(str)
        ).astype(int)
        labelled_parts.append(validation_points)
    return pd.concat(labelled_parts, ignore_index=True)


def _attribute_columns(points: pd.DataFrame) -> list[str]:
    excluded = {
        "case",
        "event",
        "time",
        "case_id",
        "position",
        "current_activity",
        "state",
        "ground_truth",
        "prediction",
        "is_correct",
        "Variant",
        "Variant index",
        "Variant.1",
    }
    return [column for column in points.columns if column not in excluded]


def _fit_encoder(
    frame: pd.DataFrame, min_category_frequency: int
) -> tuple[TreeEncoder, pd.DataFrame]:
    raw = frame.copy()
    categorical_columns = [
        column
        for column in raw.columns
        if pd.api.types.is_object_dtype(raw[column])
        or pd.api.types.is_string_dtype(raw[column])
        or pd.api.types.is_bool_dtype(raw[column])
    ]
    frequent_values: dict[str, set[str]] = {}
    for column in categorical_columns:
        values = raw[column].fillna("__MISSING__").astype(str)
        counts = values.value_counts(dropna=False)
        frequent_values[column] = set(
            counts[counts > min_category_frequency].index.astype(str)
        )
        raw[column] = values.where(values.isin(frequent_values[column]), "OTHER")
    encoded = pd.get_dummies(raw, drop_first=True).fillna(0)
    feature_to_attribute = {}
    for feature in encoded.columns:
        candidates = [
            column
            for column in frame.columns
            if feature == column or feature.startswith(f"{column}_")
        ]
        feature_to_attribute[feature] = max(candidates, key=len) if candidates else feature
    encoder = TreeEncoder(
        raw_columns=list(frame.columns),
        categorical_columns=categorical_columns,
        frequent_values=frequent_values,
        encoded_columns=list(encoded.columns),
        feature_to_attribute=feature_to_attribute,
    )
    return encoder, encoded


def _path_details(
    classifier: DecisionTreeClassifier,
    feature_names: list[str],
    feature_to_attribute: dict[str, str],
) -> dict[int, tuple[list[str], dict[str, float]]]:
    tree = classifier.tree_
    details: dict[int, tuple[list[str], dict[str, float]]] = {}

    def recurse(
        node: int, conditions: list[str], contributions: dict[str, float]
    ) -> None:
        feature_index = tree.feature[node]
        if feature_index == _tree.TREE_UNDEFINED:
            total = sum(contributions.values())
            normalized = (
                {key: value / total for key, value in contributions.items()}
                if total > 0
                else {}
            )
            details[node] = (conditions, normalized)
            return
        feature = feature_names[feature_index]
        threshold = float(tree.threshold[node])
        attribute = feature_to_attribute.get(feature, feature)
        parent_weight = tree.weighted_n_node_samples[node] * tree.impurity[node]
        left = tree.children_left[node]
        right = tree.children_right[node]
        child_weight = (
            tree.weighted_n_node_samples[left] * tree.impurity[left]
            + tree.weighted_n_node_samples[right] * tree.impurity[right]
        )
        decrease = max(0.0, float(parent_weight - child_weight))
        next_contributions = dict(contributions)
        next_contributions[attribute] = next_contributions.get(attribute, 0.0) + decrease
        is_dummy = feature != attribute and feature.startswith(f"{attribute}_")
        if is_dummy and np.isclose(threshold, 0.5):
            category = feature[len(attribute) + 1 :]
            left_condition = f"{attribute} != {category}"
            right_condition = f"{attribute} = {category}"
        else:
            left_condition = f"{feature} <= {threshold:.3g}"
            right_condition = f"{feature} > {threshold:.3g}"
        recurse(
            left,
            conditions + [left_condition],
            next_contributions,
        )
        recurse(
            right,
            conditions + [right_condition],
            next_contributions,
        )

    recurse(0, [], {})
    return details


def _train_routers_and_rules(
    labelled_points: pd.DataFrame,
    error_threshold: float,
    max_depth: int,
    min_samples_leaf: int,
    min_category_frequency: int,
    random_state: int,
) -> tuple[dict[str, Router], list[ExceptionRule]]:
    routers: dict[str, Router] = {}
    pending_rules: list[tuple[float, str, int, list[str], int, int, dict[str, float]]] = []
    attributes = _attribute_columns(labelled_points)
    for activity, subset in labelled_points.groupby("current_activity", sort=True):
        y = subset["is_correct"].astype(int).to_numpy()
        if len(np.unique(y)) < 2:
            continue
        encoder, encoded = _fit_encoder(
            subset[attributes], min_category_frequency
        )
        if encoded.shape[1] == 0:
            continue
        classifier = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=min_samples_leaf,
            class_weight="balanced",
            random_state=random_state,
        )
        classifier.fit(encoded, y)
        leaves = classifier.apply(encoded)
        details = _path_details(
            classifier, encoder.encoded_columns, encoder.feature_to_attribute
        )
        router = Router(str(activity), classifier, encoder)
        routers[str(activity)] = router
        for leaf_id in np.unique(leaves):
            mask = leaves == leaf_id
            support = int(mask.sum())
            error_count = int((y[mask] == 0).sum())
            error_rate = error_count / support if support else 0.0
            if error_rate < error_threshold:
                continue
            conditions, importance = details[int(leaf_id)]
            pending_rules.append(
                (
                    error_rate,
                    str(activity),
                    int(leaf_id),
                    conditions,
                    support,
                    error_count,
                    importance,
                )
            )
    pending_rules.sort(key=lambda item: (-item[0], item[1], item[2]))
    rules = []
    for rule_id, item in enumerate(pending_rules, 1):
        error_rate, activity, leaf_id, conditions, support, error_count, importance = item
        rule = ExceptionRule(
            rule_id=rule_id,
            activity=activity,
            leaf_id=leaf_id,
            conditions=conditions,
            error_rate=error_rate,
            support=support,
            error_count=error_count,
            attribute_importance=importance,
        )
        rules.append(rule)
        routers[activity].selected_leaf_to_rule[leaf_id] = rule_id
    return routers, rules


def route_points(points: pd.DataFrame, routers: dict[str, Router]) -> pd.Series:
    routed = pd.Series(0, index=points.index, dtype=int)
    for activity, subset in points.groupby("current_activity", sort=False):
        router = routers.get(str(activity))
        if router is None:
            continue
        encoded = router.encoder.transform(subset[router.encoder.raw_columns])
        leaves = router.classifier.apply(encoded)
        routed.loc[subset.index] = [
            router.selected_leaf_to_rule.get(int(leaf), 0) for leaf in leaves
        ]
    return routed


def _evaluate(
    test_points: pd.DataFrame,
    main_model: MarkovModel,
    subprocess_models: dict[int, MarkovModel],
    routers: dict[str, Router],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    routed = route_points(test_points, routers)
    main_predictions = []
    proposed_predictions = []
    selected_rules = []
    for index, row in test_points.iterrows():
        state = tuple(row["state"])
        main_prediction = main_model.predict(state, allow_backoff=True)[0]
        rule_id = int(routed.at[index])
        proposed_prediction = main_prediction
        selected_rule = 0
        subprocess = subprocess_models.get(rule_id)
        if subprocess is not None and subprocess.has_state(state):
            local_prediction = subprocess.predict(state, allow_backoff=False)[0]
            if local_prediction:
                proposed_prediction = local_prediction
                selected_rule = rule_id
        main_predictions.append(main_prediction)
        proposed_predictions.append(proposed_prediction)
        selected_rules.append(selected_rule)
    details = test_points.copy()
    details["main_prediction"] = main_predictions
    details["proposed_prediction"] = proposed_predictions
    details["selected_rule"] = selected_rules
    truth = details["ground_truth"].astype(str)
    rows = []
    for name, predictions in (
        ("SPM", main_predictions),
        ("Proposed", proposed_predictions),
    ):
        rows.append(
            {
                "Method": name,
                "Accuracy": accuracy_score(truth, predictions),
                "Weighted-F1": f1_score(
                    truth, predictions, average="weighted", zero_division=0
                ),
                "Macro-F1": f1_score(
                    truth, predictions, average="macro", zero_division=0
                ),
            }
        )
    return pd.DataFrame(rows), details


def train_event_log_toolkit(
    csv_path: str | Path,
    order: int = 3,
    test_ratio: float = 0.2,
    oof_folds: int = 5,
    error_threshold: float = 0.5,
    max_depth: int = 5,
    min_samples_leaf: int = 20,
    min_category_frequency: int = 10,
    random_state: int = 42,
) -> ToolkitResult:
    log = load_event_log(csv_path)
    train_ids, test_ids = split_case_ids(log, test_ratio, random_state)
    train_log = log[log["case"].isin(set(train_ids))].copy()
    test_log = log[log["case"].isin(set(test_ids))].copy()
    labelled = _oof_labels(train_log, order, oof_folds, random_state)
    train_points = prediction_points(train_log, order)
    test_points = prediction_points(test_log, order)
    main_model = MarkovModel.build(train_points, order)
    routers, rules = _train_routers_and_rules(
        labelled,
        error_threshold,
        max_depth,
        min_samples_leaf,
        min_category_frequency,
        random_state,
    )
    train_routes = route_points(train_points, routers)
    subprocess_models = {}
    for rule in rules:
        subset = train_points.loc[train_routes == rule.rule_id]
        if not subset.empty:
            subprocess_models[rule.rule_id] = MarkovModel.build(subset, order)
    metrics, details = _evaluate(
        test_points, main_model, subprocess_models, routers
    )
    return ToolkitResult(
        dataset=Path(csv_path).name,
        train_cases=len(train_ids),
        test_cases=len(test_ids),
        train_points=len(train_points),
        test_points=len(test_points),
        order=order,
        error_threshold=error_threshold,
        main_model=main_model,
        subprocess_models=subprocess_models,
        rules=rules,
        routers=routers,
        metrics=metrics,
        predictions=details,
        training_log=train_log,
    )


def train_helpdesk_toolkit(*args, **kwargs) -> ToolkitResult:
    """Backward-compatible alias for the original Helpdesk-only prototype."""
    return train_event_log_toolkit(*args, **kwargs)


def model_to_dot(
    model: MarkovModel,
    title: str,
    max_edges: int = 40,
    compact: bool = False,
) -> str:
    edge_counts = model.edge_counts()
    selected = edge_counts.most_common(max_edges)
    nodes = sorted({node for edge, _ in selected for node in edge})
    graph_options = (
        'rankdir=LR, bgcolor="transparent", size="9,4!", ratio=compress, '
        'nodesep=0.20, ranksep=0.35, fontsize=12'
        if compact
        else 'rankdir=LR, bgcolor="transparent"'
    )
    node_options = (
        'shape=box, style="rounded,filled", fillcolor="#D7EFF8", '
        'color="#26647A", fontsize=9, margin="0.06,0.04"'
        if compact
        else 'shape=box, style="rounded,filled", fillcolor="#D7EFF8", '
        'color="#26647A"'
    )
    edge_options = (
        'color="#4F6570", fontcolor="#27343A", fontsize=8, arrowsize=0.7'
        if compact
        else 'color="#4F6570", fontcolor="#27343A"'
    )
    lines = [
        "digraph ProcessModel {",
        'graph [%s, label="%s", labelloc=t];'
        % (graph_options, title.replace('"', '\\"')),
        f"node [{node_options}];",
        f"edge [{edge_options}];",
    ]
    for node in nodes:
        safe = str(node).replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'"{safe}";')
    for (source, target), count in selected:
        source = str(source).replace("\\", "\\\\").replace('"', '\\"')
        target = str(target).replace("\\", "\\\\").replace('"', '\\"')
        lines.append(f'"{source}" -> "{target}" [label="{count}"];')
    lines.append("}")
    return "\n".join(lines)


def markov_paths_to_dot(
    model: MarkovModel,
    title: str,
    max_states: int = 8,
    max_targets_per_state: int = 5,
) -> str:
    """Visualize Markov states as activity paths with branching successors.

    A state such as (A, B, C) is drawn as A -> B -> C, rather than as one
    compound node.  Successor activities branch from C and their edge labels
    show the rule-local transition counts.  Node identifiers are unique per
    state so unrelated histories with the same activity label are not merged.
    """
    ranked_states = sorted(
        model.counts.items(),
        key=lambda item: (-sum(item[1].values()), tuple(map(str, item[0]))),
    )[:max_states]

    def quote(value: Any) -> str:
        return str(value).replace("\\", "\\\\").replace('"', '\\"')

    lines = [
        "digraph MarkovPaths {",
        'graph [rankdir=LR, bgcolor="transparent", label="%s", labelloc=t, '
        'nodesep=0.18, ranksep=0.35, fontsize=12, newrank=true];'
        % quote(title),
        'node [shape=box, style="rounded,filled", fillcolor="#FFFFFF", '
        'color="#66757D", fontsize=9, margin="0.06,0.04"];',
        'edge [color="#4F6570", fontcolor="#27343A", fontsize=8, arrowsize=0.7];',
    ]
    for state_index, (state, target_counts) in enumerate(ranked_states):
        lines.append(f"subgraph cluster_state_{state_index} {{")
        lines.append('color="#D9E1E5"; style="rounded"; penwidth=0.7;')
        state_nodes = []
        for position, activity in enumerate(state):
            node_id = f"s{state_index}_h{position}"
            state_nodes.append(node_id)
            lines.append(f'{node_id} [label="{quote(activity)}"];')
        for source, target in zip(state_nodes, state_nodes[1:]):
            lines.append(f"{source} -> {target};")
        if state_nodes:
            last_node = state_nodes[-1]
            selected_targets = sorted(
                target_counts.items(), key=lambda item: (-item[1], str(item[0]))
            )[:max_targets_per_state]
            for target_index, (activity, count) in enumerate(selected_targets):
                target_id = f"s{state_index}_t{target_index}"
                lines.append(
                    f'{target_id} [label="{quote(activity)}", fillcolor="#F1E8D8", '
                    'color="#8A7655"];'
                )
                lines.append(
                    f'{last_node} -> {target_id} [label="{int(count)}", penwidth=1.2];'
                )
        lines.append("}")
    lines.append("}")
    return "\n".join(lines)


def discover_main_process_views(training_log: pd.DataFrame) -> dict[str, str]:
    """Discover BPMN and Petri-net reference views from the training log.

    These views describe the control flow discovered by Inductive Miner. They
    are explanatory reference models and are not used for Markov prediction.
    """
    import pm4py
    from pm4py.visualization.bpmn import visualizer as bpmn_visualizer
    from pm4py.visualization.petri_net import visualizer as petri_visualizer

    frame = training_log.copy()
    frame["case:concept:name"] = frame["case"].astype(str)
    frame["concept:name"] = frame["event"].astype(str)
    positions = frame.groupby("case", sort=False).cumcount()
    frame["time:timestamp"] = pd.Timestamp("2000-01-01") + pd.to_timedelta(
        positions, unit="s"
    )
    formatted = frame[
        ["case:concept:name", "concept:name", "time:timestamp"]
    ]
    process_tree = pm4py.discover_process_tree_inductive(formatted)
    bpmn = pm4py.convert_to_bpmn(process_tree)
    net, initial_marking, final_marking = pm4py.convert_to_petri_net(process_tree)
    bpmn_graph = bpmn_visualizer.apply(bpmn)
    petri_graph = petri_visualizer.apply(
        net, initial_marking, final_marking
    )
    return {
        "BPMN": bpmn_graph.source,
        "Petri net": petri_graph.source,
    }

