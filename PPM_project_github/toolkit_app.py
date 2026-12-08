"""Streamlit UI for an 80/20 Helpdesk demonstration of the proposed method."""

from pathlib import Path

import pandas as pd
import streamlit as st

from toolkit_core import (
    discover_main_process_views,
    markov_paths_to_dot,
    model_to_dot,
    train_event_log_toolkit,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"

st.set_page_config(
    page_title="Exception-Rule Process Model Toolkit",
    page_icon="🔀",
    layout="wide",
)

st.title("Exception-Rule Process Model Toolkit")
st.caption("Case-disjoint 80:20 holdout evaluation")

available_logs = sorted(DATA_DIR.glob("*.csv"), key=lambda path: path.name.lower())
if not available_logs:
    st.error(f"No CSV event logs were found in: {DATA_DIR}")
    st.stop()

with st.sidebar:
    st.header("Event log")
    default_index = next(
        (index for index, path in enumerate(available_logs) if path.name == "Helpdesk.csv"),
        0,
    )
    selected_log = st.selectbox(
        "CSV file in the data folder",
        available_logs,
        index=default_index,
        format_func=lambda path: path.name,
    )
    st.header("Model settings")
    order = st.slider("Markov order n", 1, 7, 3)
    error_threshold = st.slider(
        "Exception-rule threshold", 0.1, 0.9, 0.5, 0.05
    )
    max_depth = st.slider("Decision-tree max depth", 1, 10, 5)
    build = st.button("Build models", type="primary", use_container_width=True)

if build:
    with st.spinner("Building the main model, exception rules, and subprocess models..."):
        st.session_state["toolkit_result"] = train_event_log_toolkit(
            selected_log,
            order=order,
            test_ratio=0.2,
            oof_folds=5,
            error_threshold=error_threshold,
            max_depth=max_depth,
            min_samples_leaf=20,
            min_category_frequency=10,
        )

result = st.session_state.get("toolkit_result")
if result is None:
    st.info("Use the sidebar button to build the Helpdesk models.")
    st.stop()

summary_columns = st.columns(5)
summary_columns[0].metric("Dataset", result.dataset)
summary_columns[1].metric("Training / test cases", f"{result.train_cases:,} / {result.test_cases:,}")
summary_columns[2].metric("Test points", f"{result.test_points:,}")
summary_columns[3].metric("Exception rules", f"{len(result.rules):,}")
summary_columns[4].metric(
    "Subprocess models", f"{len(result.subprocess_models):,}"
)

st.subheader("Process model explorer")
rule_by_id = {rule.rule_id: rule for rule in result.rules}
options = ["Main process model"] + [
    f"Rule {rule.rule_id}: {rule.activity} ({rule.error_rate:.1%} error)"
    for rule in result.rules
    if rule.rule_id in result.subprocess_models
]
selected = st.selectbox("Displayed model", options)

if selected == "Main process model":
    selected_model = result.main_model
    title = "Main process model"
    selected_rule = None
    representation = st.selectbox(
        "Main-process-model representation",
        ["DFG", "BPMN", "Petri net"],
    )
else:
    selected_rule_id = int(selected.split(":", 1)[0].split()[1])
    selected_rule = rule_by_id[selected_rule_id]
    selected_model = result.subprocess_models[selected_rule_id]
    title = f"Subprocess model for Rule {selected_rule_id}"
    representation = "DFG"
    st.caption("Subprocess models are displayed as DFGs.")

if representation == "DFG":
    if selected_rule is None:
        max_edges = st.slider("Maximum displayed transitions", 10, 100, 40, 5)
        graph_source = model_to_dot(
            selected_model,
            title,
            max_edges=max_edges,
        )
        expand_to_width = True
    else:
        max_states = st.slider("Maximum displayed histories", 1, 20, 8, 1)
        graph_source = markov_paths_to_dot(
            selected_model,
            title,
            max_states=max_states,
        )
        expand_to_width = False
    st.graphviz_chart(
        graph_source,
        use_container_width=expand_to_width,
    )
    if selected_rule is None:
        st.caption(
            "Edges show transition counts. When the display limit is exceeded, "
            "the most frequent transitions are shown."
        )
    else:
        st.caption(
            "Each row shows an n-th-order activity history. Beige nodes are "
            "possible next activities, and the final edge labels show local "
            "transition counts. The most frequent histories are shown first."
        )
else:
    cache_key = f"discovery_views::{result.dataset}"
    if cache_key not in st.session_state:
        with st.spinner(f"Discovering the {representation} model..."):
            st.session_state[cache_key] = discover_main_process_views(
                result.training_log
            )
    st.graphviz_chart(
        st.session_state[cache_key][representation],
        use_container_width=True,
    )
    st.caption(
        "This reference model is discovered from the 80% training log using "
        "Inductive Miner. Next-activity prediction still uses the n-th-order "
        "Markov model."
    )

if selected_rule is not None:
    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"### Rule {selected_rule.rule_id}")
        st.write(f"**Current activity:** {selected_rule.activity}")
        st.markdown("**Conditions (all must be satisfied):**")
        if selected_rule.conditions:
            for number, condition in enumerate(selected_rule.conditions, start=1):
                st.markdown(f"{number}. `{condition}`")
        else:
            st.markdown("1. `ALL DATA`")
    with right:
        st.markdown("### Attribute importance")
        importance = pd.DataFrame(
            sorted(
                selected_rule.attribute_importance.items(),
                key=lambda item: -item[1],
            ),
            columns=["Attribute", "Path importance"],
        )
        if importance.empty:
            st.info("No split-specific importance is available for this rule.")
        else:
            st.dataframe(
                importance.style.format({"Path importance": "{:.3f}"}),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "Importance is the normalized impurity reduction contributed "
                "by each attribute along the selected root-to-leaf path."
            )

st.subheader("Exception-rule list")
rule_rows = []
for rule in result.rules:
    importance = sorted(
        rule.attribute_importance.items(), key=lambda item: -item[1]
    )
    rule_rows.append(
        {
            "Rule": rule.rule_id,
            "Current activity": rule.activity,
            "Error rate": rule.error_rate,
            "Matching training points (support)": rule.support,
            "Most important attribute": importance[0][0] if importance else "-",
            "Conditions": rule.text,
        }
    )
rule_table = pd.DataFrame(rule_rows)
if rule_table.empty:
    st.warning("No rule met the selected error-rate threshold.")
else:
    st.dataframe(
        rule_table.style.format({"Error rate": "{:.1%}"}),
        hide_index=True,
        use_container_width=True,
    )

with st.expander("Prediction details"):
    detail_columns = [
        "case_id",
        "position",
        "current_activity",
        "ground_truth",
        "main_prediction",
        "proposed_prediction",
        "selected_rule",
    ]
    st.dataframe(
        result.predictions[detail_columns],
        hide_index=True,
        use_container_width=True,
        height=400,
    )

