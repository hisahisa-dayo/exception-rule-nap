import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


CLASSIFICATION_METRIC_COLUMNS = (
    'precision',
    'recall',
    'f1',
    'precision_macro',
    'recall_macro',
    'f1_macro',
)


def calculate_classification_metrics(y_true, y_pred):
    """Return weighted and macro multiclass metrics as percentages."""
    true_values = np.asarray(y_true)
    predicted_values = np.asarray(y_pred)
    if true_values.size != predicted_values.size:
        raise ValueError(
            'y_true and y_pred must contain the same number of events: '
            f'{true_values.size} != {predicted_values.size}'
        )
    if true_values.size == 0:
        return {column: 0.0 for column in CLASSIFICATION_METRIC_COLUMNS}

    weighted = precision_recall_fscore_support(
        true_values,
        predicted_values,
        average='weighted',
        zero_division=0,
    )[:3]
    macro = precision_recall_fscore_support(
        true_values,
        predicted_values,
        average='macro',
        zero_division=0,
    )[:3]
    return {
        'precision': float(weighted[0] * 100.0),
        'recall': float(weighted[1] * 100.0),
        'f1': float(weighted[2] * 100.0),
        'precision_macro': float(macro[0] * 100.0),
        'recall_macro': float(macro[1] * 100.0),
        'f1_macro': float(macro[2] * 100.0),
    }


def get_next_activity_probabilities(
    trans_matrix, n_order_model, matrix_act_to_id,
    current_act, previous_act=None, activity_history=None, markov_order=2
):
    """Return exact n-order probabilities, with first-order fallback."""
    history = list(activity_history or [])
    if not history and markov_order == 2 and previous_act is not None:
        history = [previous_act, current_act]

    if markov_order >= 2 and len(history) >= markov_order:
        recent_history = history[-markov_order:]
        if all(act in matrix_act_to_id for act in recent_history):
            state_key = tuple(
                matrix_act_to_id[act] for act in recent_history
            )
            probs = n_order_model.get(state_key)
        else:
            probs = None
        if probs is not None and np.max(probs) > 0.0:
            return probs

    if current_act in matrix_act_to_id:
        probs = trans_matrix[matrix_act_to_id[current_act]]
        if np.max(probs) > 0.0:
            return probs

    return None


def predict_next_activity(
    trans_matrix, n_order_model, matrix_act_to_id, id_to_act,
    current_act, previous_act=None, activity_history=None, markov_order=2
):
    probs = get_next_activity_probabilities(
        trans_matrix, n_order_model, matrix_act_to_id,
        current_act, previous_act, activity_history, markov_order
    )
    return id_to_act[np.argmax(probs)] if probs is not None else ""


def evaluate_pm_on_train(
    trans_matrix, matrix_act_to_id, train_data_with_ids,
    n_order_model=None, history_length=None, markov_order=2
):
    id_to_act = {v: k for k, v in matrix_act_to_id.items()}
    if n_order_model is None:
        n_order_model = {}

    results = []
    for case_id, trace in train_data_with_ids:
        trace_len = len(trace)
        if trace_len < 2:
            continue

        for step_idx in range(1, trace_len):
            previous_act = trace[step_idx - 2] if step_idx >= 2 else None
            current_act = trace[step_idx - 1]
            ground_truth = trace[step_idx]
            observed_prefix = trace[:step_idx]
            current_activity_count = observed_prefix.count(current_act)
            consecutive_loop_count = 0
            for activity in reversed(observed_prefix):
                if activity != current_act:
                    break
                consecutive_loop_count += 1
            predicted_event = predict_next_activity(
                trans_matrix,
                n_order_model,
                matrix_act_to_id,
                id_to_act,
                current_act,
                previous_act,
                activity_history=observed_prefix,
                markov_order=markov_order
            )

            result = {
                'case_id': case_id,
                'step_index': step_idx,
                'previous_activity': previous_act,
                'current_activity': current_act,
                'prefix_length': step_idx,
                'current_activity_count': current_activity_count,
                'consecutive_loop_count': consecutive_loop_count,
                'previous_same_activity_count': current_activity_count - 1,
                'ground_truth': ground_truth,
                'predicted_event': predicted_event,
                'is_correct': 1 if predicted_event == ground_truth else 0
            }
            if history_length is not None:
                result['activity_history'] = tuple(
                    observed_prefix[-history_length:]
                )
            results.append(result)

    return pd.DataFrame(results)

