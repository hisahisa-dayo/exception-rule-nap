import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import argparse
import sys
import io
import contextlib
import time
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
from pathlib import Path
import pm4py
from sklearn.model_selection import KFold

sys.path.append('./scripts')
from preprocessor import Preprocessor
from attribute_filter import COMMON_EXCLUDED_ATTRIBUTE_COLUMNS
from pm4py_dfg import ProcessModelGenerator
from pm_evaluator import (
    CLASSIFICATION_METRIC_COLUMNS,
    calculate_classification_metrics,
    evaluate_pm_on_train,
    predict_next_activity,
)
from dt_router import (
    carry_forward_case_attributes,
    train_decision_tree_router,
)
from attribute_transition import assign_model_keys
from bi_lstm import run_bi_lstm_fold
from process_transformer import run_process_transformer_fold
from process_transformer_original import run_original_process_transformer_fold
from switch_transformer import run_switch_transformer_fold
from best import run_best_fold

IMPLEMENTED_METHODS = {
    'proposed', 'proposed_case_wide',
    'single_pm', 'bi_lstm', 'transformer_one_tr', 'transformer_process',
    'transformer_switch', 'best'
}

EVENT_LOG_COLUMN_ALIASES = {
    'case': ('case', 'case:concept:name'),
    'event': ('event', 'concept:name'),
    'time': ('time', 'time:timestamp'),
}


def resolve_event_log_columns(log_file_path):
    """Resolve standardized or original XES-derived CSV column names."""
    columns = pd.read_csv(
        log_file_path, sep=',', nrows=0, keep_default_na=False
    ).columns
    resolved = {}
    for standard_name, aliases in EVENT_LOG_COLUMN_ALIASES.items():
        source_name = next((name for name in aliases if name in columns), None)
        if source_name is None:
            raise ValueError(
                f"Missing {standard_name!r} column in {log_file_path}. "
                f"Expected one of: {aliases}"
            )
        resolved[standard_name] = source_name
    return resolved


def standardize_event_log_columns(frame, resolved_columns):
    """Return a frame with case/event/time names used by the experiment code."""
    rename_map = {
        source_name: standard_name
        for standard_name, source_name in resolved_columns.items()
        if source_name != standard_name
    }
    return frame.rename(columns=rename_map)


def apply_dataset_specific_exclusions(args):
    """Apply exclusions that are valid only for a particular event log."""
    dataset_name = Path(args.data_set).stem.lower()
    if dataset_name in {'bpi2019', 'bpic2019'}:
        excluded = ('case:Name', 'User')
        for column in excluded:
            if column not in args.proposed_excluded_attribute_columns:
                args.proposed_excluded_attribute_columns.append(column)
            if column not in args.bi_lstm_excluded_attribute_columns:
                args.bi_lstm_excluded_attribute_columns.append(column)


class Args:
    def __init__(self):
        #self.data_set = 'Helpdesk.csv'
        #self.data_set = 'BPIC2012.csv'
        #self.data_set = 'BPI2013_closed.csv'
        #self.data_set = 'BPIC2017.csv'
        #self.data_set = 'Hospital.csv'
        #self.data_set = 'BPIC2020_RFP.csv'
        #self.data_set = 'BPIC2020_PTC.csv'
        #self.data_set = 'receipt.csv'
        #self.data_set = 'sepsis.csv'
        self.data_set = 'Road.csv'

        self.data_dir = './data/'
        self.result_dir = './results/'

        # Select one method:
        # proposed, proposed_case_wide, single_pm, bi_lstm,
        # transformer_one_tr, transformer_process, transformer_switch, best
        self.experiment_method = 'best'
        self.num_folds = 10
        self.random_state = 42
        self.use_transition_matrix = True
        self.cross_validation = False
        self.task = 'act_pred_'

        self.min_support_ratio = 0.005
        self.error_threshold = 0.50

        # Generate the decision-tree router's correct/error labels from
        # case-level out-of-fold predictions inside each outer training fold.
        self.router_label_oof_folds = 5

        # Number of recent activities used by both the Main Model and each
        # rule-local Markov state. Supported range: 1 to 7.
        self.markov_order = 3

        # Use a rule-local transition only when the exact
        # n-activity state has enough examples.
        self.local_transition_min_support = 20

        # Carry the latest attribute value observed up to the current event.
        # This is causal forward filling; future event values are never used.
        self.carry_forward_attributes = True

        # Business attributes excluded from the decision-tree router.
        self.proposed_excluded_attribute_columns = list(
            COMMON_EXCLUDED_ATTRIBUTE_COLUMNS
        )

        # Saving DFG images for every fold can be slow and creates many files.
        self.save_model_images = False
        self.num_saved_sub_models = 5
        self.print_submodel_diagnostics = False

        # Bi-LSTM baseline settings.
        self.bi_lstm_units = 100
        self.bi_lstm_dropout = 0.2
        self.bi_lstm_learning_rate = 0.002
        self.bi_lstm_epochs = 100
        self.bi_lstm_batch_size = 64
        self.bi_lstm_validation_split = 0.1
        self.bi_lstm_patience = 10
        self.bi_lstm_min_delta = 0.0
        self.bi_lstm_verbose = 1
        # Elkhawaga et al. (2022): keep categorical values occurring more
        # than 10 times in training data; group the rest into OTHER.
        self.categorical_min_frequency = 10
        self.bi_lstm_excluded_attribute_columns = list(
            COMMON_EXCLUDED_ATTRIBUTE_COLUMNS
        )

        # One-Tr settings (Rivera Lazo and Nanculef, 2022). The paper's most
        # stable next-activity variant uses Activity + Resource. Timestamp
        # features are available as late fusion but disabled by default.
        self.transformer_use_resource = True
        self.transformer_resource_column_aliases = (
            'org:resource', 'Resource', 'resource', 'org:group'
        )
        self.transformer_additional_categorical_columns = []
        self.transformer_additional_numeric_columns = []
        self.transformer_use_timestamp_features = False

        # One-Tr dimensions follow the published ProcessTransformer study.
        self.transformer_embedding_dim = 36
        self.transformer_num_heads = 4
        self.transformer_key_dim = 36
        self.transformer_ff_dim = 64
        self.transformer_dropout = 0.1
        self.transformer_learning_rate = 0.001
        self.transformer_batch_size = 64
        self.transformer_epochs = 100
        self.transformer_validation_split = 0.1
        self.transformer_patience = 10
        self.transformer_min_delta = 0.0
        self.transformer_verbose = 1

        # Original ProcessTransformer settings (Bukhsh et al., 2021).
        # Its public next-activity model uses only the Activity prefix.
        self.process_transformer_embedding_dim = 36
        self.process_transformer_num_heads = 4
        self.process_transformer_ff_dim = 64
        self.process_transformer_dropout = 0.1
        self.process_transformer_learning_rate = 0.001
        self.process_transformer_batch_size = 64
        self.process_transformer_epochs = 100
        self.process_transformer_validation_split = 0.1
        self.process_transformer_patience = 10
        self.process_transformer_min_delta = 0.0
        self.process_transformer_verbose = 1

        # Switch-Transformer PPM settings (Nguyen, Pham, and Kim, 2025).
        # The paper used batch size 24 and an 80/20 holdout.  Batch size 64,
        # case-level 10-fold CV, and a 10% training-only validation split are
        # retained here for a fair comparison with this project's baselines.
        self.switch_transformer_embedding_dim = 32
        self.switch_transformer_num_heads = 4
        self.switch_transformer_key_dim = 32
        self.switch_transformer_ff_dim = 32
        self.switch_transformer_num_experts = 6
        self.switch_transformer_dropout = 0.1
        self.switch_transformer_router_aux_loss = 0.01
        # Ablation profiles keep the paper-defined Switch-Transformer core
        # unchanged while testing improvements in components the paper leaves
        # unspecified.  Choices: baseline, stable_router, contextual_head,
        # combined.
        self.switch_transformer_profile = 'combined'
        self.switch_transformer_router_jitter = 0.1
        self.switch_transformer_router_z_loss = 0.001
        self.switch_transformer_classification_hidden_dim = 64
        self.switch_transformer_learning_rate = 0.001
        self.switch_transformer_batch_size = 64
        self.switch_transformer_epochs = 100
        self.switch_transformer_validation_split = 0.1
        self.switch_transformer_patience = 10
        self.switch_transformer_min_delta = 0.0
        self.switch_transformer_verbose = 1

        # BEST settings (activity-only NAP). Pattern sizes are odd because
        # bilateral expansion adds one activity on each side of the center.
        self.best_max_pattern_size_train = 3
        self.best_max_pattern_size_eval = 3
        self.best_process_stage_width_percentage = 0.10
        self.best_selection_method = 'PROB_LEN_DIST'
        self.best_min_freq = 0.0001


def build_clean_cases(preprocessor):
    ids_list = preprocessor.data_structure['data']['ids_process_instances']
    instances_list = preprocessor.data_structure['data']['process_instances']
    all_cases_with_ids = list(zip(ids_list, instances_list))

    cleaned_cases_with_ids = []
    noise_activities = ['!', '_END_']
    for case_id, trace in all_cases_with_ids:
        cleaned_trace = [act for act in trace if act not in noise_activities]
        if len(cleaned_trace) > 1:
            cleaned_cases_with_ids.append((case_id, cleaned_trace))

    return cleaned_cases_with_ids


def build_global_activity_dict(cleaned_cases_with_ids):
    global_activities = set()
    for _, trace in cleaned_cases_with_ids:
        global_activities.update(trace)
    return {act: idx for idx, act in enumerate(sorted(global_activities))}


def evaluate_process_model_out_of_fold(
    train_data_with_ids,
    activity_to_id,
    markov_order,
    num_folds=5,
    random_state=42,
):
    """Return case-level OOF predictions used as router error labels.

    Every case is evaluated by a process model whose transition counts were
    fitted without that case.  This avoids optimistic in-sample labels while
    keeping the outer test fold completely untouched.
    """
    num_cases = len(train_data_with_ids)
    if num_cases < 2:
        raise ValueError(
            'At least two training cases are required for OOF router labels.'
        )

    n_splits = min(int(num_folds), num_cases)
    if n_splits < 2:
        raise ValueError('router_label_oof_folds must be at least 2.')

    splitter = KFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )
    case_indices = np.arange(num_cases)
    oof_frames = []

    for inner_fold, (fit_indices, holdout_indices) in enumerate(
        splitter.split(case_indices), 1
    ):
        fitting_records = [train_data_with_ids[i] for i in fit_indices]
        holdout_records = [train_data_with_ids[i] for i in holdout_indices]
        fitting_traces = [trace for _, trace in fitting_records]

        generator = ProcessModelGenerator(fitting_traces, activity_to_id)
        (
            transition_matrix,
            matrix_act_to_id,
            _,
            _,
            _,
            n_order_model,
        ) = generator.calculate_transition_matrix(markov_order=markov_order)

        fold_frame = evaluate_pm_on_train(
            transition_matrix,
            matrix_act_to_id,
            holdout_records,
            n_order_model,
            history_length=markov_order,
            markov_order=markov_order,
        )
        fold_frame['router_label_oof_fold'] = inner_fold
        oof_frames.append(fold_frame)

        print(
            f'  Router-label OOF {inner_fold}/{n_splits}: '
            f'fit_cases={len(fitting_records)}, '
            f'holdout_cases={len(holdout_records)}'
        )

    if not oof_frames:
        return pd.DataFrame()

    result = pd.concat(oof_frames, ignore_index=True)
    expected_events = sum(len(trace) - 1 for _, trace in train_data_with_ids)
    if len(result) != expected_events:
        raise RuntimeError(
            'OOF router-label event count mismatch: '
            f'expected={expected_events}, actual={len(result)}'
        )
    return result


def _local_state_key(row, markov_order=2):
    """Return a fixed-width state made from the latest observed activities."""
    history = row.get('activity_history')
    if isinstance(history, (tuple, list, np.ndarray)):
        normalized = [str(activity) for activity in history]
    else:
        normalized = []
        if not pd.isna(row.get('previous_activity')):
            normalized.append(str(row['previous_activity']))
        normalized.append(str(row['current_activity']))

    normalized = normalized[-markov_order:]
    padding = ['__START__'] * (markov_order - len(normalized))
    return tuple(padding + normalized)


def build_rule_local_transition_models(
    df_train, router_models, selected_rules, markov_order=2
):
    """Build rule-specific distributions from matched prediction points only."""
    required_columns = [
        'previous_activity', 'current_activity', 'ground_truth'
    ]
    if 'activity_history' in df_train.columns:
        required_columns.append('activity_history')

    if '_router_leaf_id' in df_train.columns:
        # train_decision_tree_router cached these leaf IDs while its encoded
        # feature matrices were still in memory.  Join only selected leaves,
        # rather than one-hot encoding and routing every training point again.
        rule_lookup = pd.DataFrame([
            {
                'current_activity': rule['Activity'],
                '_router_leaf_id': int(rule['Leaf_ID']),
                'model_key': f'sub_{rank}',
            }
            for rank, rule in enumerate(selected_rules, 1)
        ])
        cached = df_train.loc[
            df_train['_router_leaf_id'].notna(),
            required_columns + ['_router_leaf_id']
        ].copy()
        cached['_router_leaf_id'] = cached['_router_leaf_id'].astype(np.int64)
        matched = cached.merge(
            rule_lookup,
            on=['current_activity', '_router_leaf_id'],
            how='inner',
            sort=False,
            validate='many_to_one'
        )
    else:
        # Backward-compatible path for callers that provide a frame created by
        # an older router without cached training leaf IDs.
        model_keys = assign_model_keys(
            df_train, router_models, selected_rules
        ).astype(str)
        matched_mask = model_keys != 'main'
        matched = df_train.loc[matched_mask, required_columns].copy()
        matched['model_key'] = model_keys.loc[matched_mask].to_numpy()

    if matched.empty:
        return {}, Counter()

    matched['_state_key'] = matched.apply(
        _local_state_key, axis=1, markov_order=markov_order
    )
    matched['_ground_truth_key'] = matched['ground_truth'].astype(str)

    grouped_counts = matched.groupby(
        ['model_key', '_state_key', '_ground_truth_key'],
        sort=False,
        dropna=False
    ).size()

    counts = defaultdict(lambda: defaultdict(Counter))
    for (model_key, state, ground_truth), count in grouped_counts.items():
        counts[str(model_key)][state][ground_truth] = int(count)

    matched_points = Counter({
        str(model_key): int(count)
        for model_key, count in matched['model_key'].value_counts(
            sort=False
        ).items()
    })

    models = {
        model_key: {
            state: Counter(activity_counts)
            for state, activity_counts in state_counts.items()
        }
        for model_key, state_counts in counts.items()
    }
    return models, matched_points


def get_rule_local_probabilities(
    local_models, model_key, row, min_support, activity_to_id,
    markov_order=2
):
    """Return local probabilities, or None when the main PM must be used."""
    state = _local_state_key(row, markov_order=markov_order)
    counts = local_models.get(str(model_key), {}).get(state)
    if not counts:
        return None, 0

    support = int(sum(counts.values()))
    if support < min_support:
        return None, support

    probabilities = np.zeros(len(activity_to_id), dtype=float)
    for activity, count in counts.items():
        activity_id = activity_to_id.get(activity)
        if activity_id is not None:
            probabilities[activity_id] = float(count) / support
    if np.max(probabilities) <= 0.0:
        return None, support
    return probabilities, support


def build_case_wide_transition_models(
    selected_rules, train_data_with_ids, activity_to_id, markov_order=2
):
    """Build the legacy submodel from every transition in matched cases."""
    normalized_train = [
        (str(case_id), trace) for case_id, trace in train_data_with_ids
    ]
    sources = {}
    for rank, rule in enumerate(selected_rules, 1):
        case_ids = {str(case_id) for case_id in rule['Case_IDs']}
        traces = [
            trace for case_id, trace in normalized_train
            if case_id in case_ids
        ]
        if not traces:
            continue
        generator = ProcessModelGenerator(traces, activity_to_id)
        matrix, _, _, _, _, n_order_model = (
            generator.calculate_transition_matrix(markov_order=markov_order)
        )
        sources[f'sub_{rank}'] = (matrix, n_order_model)
    return sources


def apply_command_line_overrides(args):
    """Override experiment settings without editing this source file."""
    parser = argparse.ArgumentParser(
        description='Run one next-activity prediction experiment.'
    )
    parser.add_argument('--data-set')
    parser.add_argument('--experiment-method', choices=sorted(IMPLEMENTED_METHODS))
    parser.add_argument('--error-threshold', type=float)
    parser.add_argument('--markov-order', type=int)
    parser.add_argument('--router-label-oof-folds', type=int)
    parser.add_argument('--local-transition-min-support', type=int)
    parser.add_argument('--best-max-pattern-size-train', type=int)
    parser.add_argument('--best-max-pattern-size-eval', type=int)
    parser.add_argument('--best-process-stage-width-percentage', type=float)
    parser.add_argument('--best-min-freq', type=float)
    parser.add_argument(
        '--best-selection-method', choices=['PROB_LEN_DIST']
    )
    parser.add_argument(
        '--switch-transformer-profile',
        choices=[
            'baseline', 'stable_router', 'contextual_head', 'combined'
        ]
    )
    carry_group = parser.add_mutually_exclusive_group()
    carry_group.add_argument(
        '--carry-forward-attributes',
        dest='carry_forward_attributes',
        action='store_true'
    )
    carry_group.add_argument(
        '--no-carry-forward-attributes',
        dest='carry_forward_attributes',
        action='store_false'
    )
    parser.set_defaults(carry_forward_attributes=None)
    options = parser.parse_args()

    if options.data_set is not None:
        args.data_set = options.data_set
    if options.experiment_method is not None:
        args.experiment_method = options.experiment_method
    if options.error_threshold is not None:
        args.error_threshold = options.error_threshold
    if options.markov_order is not None:
        args.markov_order = options.markov_order
    if options.router_label_oof_folds is not None:
        args.router_label_oof_folds = options.router_label_oof_folds
    if options.local_transition_min_support is not None:
        args.local_transition_min_support = options.local_transition_min_support
    if options.best_max_pattern_size_train is not None:
        args.best_max_pattern_size_train = options.best_max_pattern_size_train
    if options.best_max_pattern_size_eval is not None:
        args.best_max_pattern_size_eval = options.best_max_pattern_size_eval
    if options.best_process_stage_width_percentage is not None:
        args.best_process_stage_width_percentage = (
            options.best_process_stage_width_percentage
        )
    if options.best_min_freq is not None:
        args.best_min_freq = options.best_min_freq
    if options.best_selection_method is not None:
        args.best_selection_method = options.best_selection_method
    if options.switch_transformer_profile is not None:
        args.switch_transformer_profile = options.switch_transformer_profile
    if options.carry_forward_attributes is not None:
        args.carry_forward_attributes = options.carry_forward_attributes
    if not 1 <= args.markov_order <= 7:
        raise ValueError(
            f'markov_order must be between 1 and 7: {args.markov_order}'
        )
    if args.router_label_oof_folds < 2:
        raise ValueError(
            'router_label_oof_folds must be at least 2: '
            f'{args.router_label_oof_folds}'
        )
    return args


def run_bi_lstm_cv_fold(
    args, fold_no, train_data_with_ids, test_data_with_ids,
    global_act_to_id, df_log_base
):
    print(f"\n=== Fold {fold_no}/{args.num_folds}: Bi-LSTM ===")
    print(f"Train Cases: {len(train_data_with_ids)}")
    print(f"Test Cases:  {len(test_data_with_ids)}")

    result = run_bi_lstm_fold(
        args,
        train_data_with_ids,
        test_data_with_ids,
        global_act_to_id,
        df_log_base
    )
    print(
        f"  > [Fold {fold_no}] Bi-LSTM: {result['correct']}/{result['test_events']} "
        f"({result['accuracy']:.2f}%)"
    )
    print(f"  > [Fold {fold_no}] Epochs: {result['epochs_trained']}")
    print(f"  > [Fold {fold_no}] Attribute features: {result['num_attribute_features']}")
    print(f"  > [Fold {fold_no}] Offline time: {result['offline_seconds']:.6f} sec")
    print(f"  > [Fold {fold_no}] Online time:  {result['online_seconds']:.6f} sec")

    return {
        'fold': fold_no,
        'method': args.experiment_method,
        'train_cases': len(train_data_with_ids),
        'test_cases': len(test_data_with_ids),
        'test_events': result['test_events'],
        'num_rules': 0,
        'num_sub_models': 0,
        'routed_events': 0,
        'main_correct': result['correct'],
        'hybrid_correct': result['correct'],
        'main_acc': result['accuracy'],
        'hybrid_acc': result['accuracy'],
        'improvement': 0.0,
        'method_correct': result['correct'],
        'method_acc': result['accuracy'],
        **{
            column: result[column]
            for column in CLASSIFICATION_METRIC_COLUMNS
        },
        'epochs_trained': result['epochs_trained'],
        'num_attribute_features': result['num_attribute_features'],
        'offline_seconds': result['offline_seconds'],
        'online_seconds': result['online_seconds'],
        'online_ms_per_event': result['online_ms_per_event']
    }


def run_process_transformer_cv_fold(
    args, fold_no, train_data_with_ids, test_data_with_ids,
    global_act_to_id, df_log_base
):
    print(f"\n=== Fold {fold_no}/{args.num_folds}: One-Tr ===")
    print(f"Train Cases: {len(train_data_with_ids)}")
    print(f"Test Cases:  {len(test_data_with_ids)}")

    result = run_process_transformer_fold(
        args,
        train_data_with_ids,
        test_data_with_ids,
        global_act_to_id,
        df_log_base
    )
    print(
        f"  > [Fold {fold_no}] One-Tr: "
        f"{result['correct']}/{result['test_events']} "
        f"({result['accuracy']:.2f}%)"
    )
    print(f"  > [Fold {fold_no}] Epochs: {result['epochs_trained']}")
    print(f"  > [Fold {fold_no}] Attribute features: {result['num_attribute_features']}")
    print(
        f"  > [Fold {fold_no}] Categorical input: "
        f"{result['categorical_attributes']}"
    )
    print(
        f"  > [Fold {fold_no}] Continuous input: "
        f"{result['continuous_features'] or '(disabled)'}"
    )
    print(f"  > [Fold {fold_no}] Offline time: {result['offline_seconds']:.6f} sec")
    print(f"  > [Fold {fold_no}] Online time:  {result['online_seconds']:.6f} sec")

    return {
        'fold': fold_no,
        'method': args.experiment_method,
        'train_cases': len(train_data_with_ids),
        'test_cases': len(test_data_with_ids),
        'test_events': result['test_events'],
        'num_rules': 0,
        'num_sub_models': 0,
        'routed_events': 0,
        'main_correct': result['correct'],
        'hybrid_correct': result['correct'],
        'main_acc': result['accuracy'],
        'hybrid_acc': result['accuracy'],
        'improvement': 0.0,
        'method_correct': result['correct'],
        'method_acc': result['accuracy'],
        **{
            column: result[column]
            for column in CLASSIFICATION_METRIC_COLUMNS
        },
        'epochs_trained': result['epochs_trained'],
        'num_attribute_features': result['num_attribute_features'],
        'categorical_attributes': result['categorical_attributes'],
        'continuous_features': result['continuous_features'],
        'offline_seconds': result['offline_seconds'],
        'online_seconds': result['online_seconds'],
        'online_ms_per_event': result['online_ms_per_event']
    }


def run_original_process_transformer_cv_fold(
    args, fold_no, train_data_with_ids, test_data_with_ids,
    global_act_to_id, df_log_base
):
    print(f"\n=== Fold {fold_no}/{args.num_folds}: ProcessTransformer ===")
    print(f"Train Cases: {len(train_data_with_ids)}")
    print(f"Test Cases:  {len(test_data_with_ids)}")

    result = run_original_process_transformer_fold(
        args,
        train_data_with_ids,
        test_data_with_ids,
        global_act_to_id,
        df_log_base
    )
    print(
        f"  > [Fold {fold_no}] ProcessTransformer: "
        f"{result['correct']}/{result['test_events']} "
        f"({result['accuracy']:.2f}%)"
    )
    print(f"  > [Fold {fold_no}] Epochs: {result['epochs_trained']}")
    print("  > Input: Activity prefixes only")
    print(f"  > [Fold {fold_no}] Offline time: {result['offline_seconds']:.6f} sec")
    print(f"  > [Fold {fold_no}] Online time:  {result['online_seconds']:.6f} sec")

    return {
        'fold': fold_no,
        'method': args.experiment_method,
        'train_cases': len(train_data_with_ids),
        'test_cases': len(test_data_with_ids),
        'test_events': result['test_events'],
        'num_rules': 0,
        'num_sub_models': 0,
        'routed_events': 0,
        'main_correct': result['correct'],
        'hybrid_correct': result['correct'],
        'main_acc': result['accuracy'],
        'hybrid_acc': result['accuracy'],
        'improvement': 0.0,
        'method_correct': result['correct'],
        'method_acc': result['accuracy'],
        **{
            column: result[column]
            for column in CLASSIFICATION_METRIC_COLUMNS
        },
        'epochs_trained': result['epochs_trained'],
        'num_attribute_features': result['num_attribute_features'],
        'categorical_attributes': result['categorical_attributes'],
        'continuous_features': result['continuous_features'],
        'offline_seconds': result['offline_seconds'],
        'online_seconds': result['online_seconds'],
        'online_ms_per_event': result['online_ms_per_event']
    }


def run_switch_transformer_cv_fold(
    args, fold_no, train_data_with_ids, test_data_with_ids,
    global_act_to_id, df_log_base
):
    print(f"\n=== Fold {fold_no}/{args.num_folds}: Switch-Transformer ===")
    print(f"Train Cases: {len(train_data_with_ids)}")
    print(f"Test Cases:  {len(test_data_with_ids)}")

    result = run_switch_transformer_fold(
        args,
        train_data_with_ids,
        test_data_with_ids,
        global_act_to_id,
        df_log_base
    )
    print(
        f"  > [Fold {fold_no}] Switch-Transformer: "
        f"{result['correct']}/{result['test_events']} "
        f"({result['accuracy']:.2f}%)"
    )
    print(f"  > [Fold {fold_no}] Epochs: {result['epochs_trained']}")
    print(f"  > [Fold {fold_no}] Experts: {result['num_experts']}")
    print(f"  > [Fold {fold_no}] Profile: {result['switch_profile']}")
    print(f"  > [Fold {fold_no}] Pooling: {result['pooling']}")
    print("  > Input: Activity prefixes only")
    print(f"  > [Fold {fold_no}] Offline time: {result['offline_seconds']:.6f} sec")
    print(f"  > [Fold {fold_no}] Online time:  {result['online_seconds']:.6f} sec")

    return {
        'fold': fold_no,
        'method': args.experiment_method,
        'train_cases': len(train_data_with_ids),
        'test_cases': len(test_data_with_ids),
        'test_events': result['test_events'],
        'num_rules': 0,
        'num_sub_models': 0,
        'routed_events': 0,
        'main_correct': result['correct'],
        'hybrid_correct': result['correct'],
        'main_acc': result['accuracy'],
        'hybrid_acc': result['accuracy'],
        'improvement': 0.0,
        'method_correct': result['correct'],
        'method_acc': result['accuracy'],
        **{
            column: result[column]
            for column in CLASSIFICATION_METRIC_COLUMNS
        },
        'epochs_trained': result['epochs_trained'],
        'num_attribute_features': result['num_attribute_features'],
        'categorical_attributes': result['categorical_attributes'],
        'continuous_features': result['continuous_features'],
        'num_experts': result['num_experts'],
        'switch_profile': result['switch_profile'],
        'router_jitter': result['router_jitter'],
        'router_z_loss': result['router_z_loss'],
        'pooling': result['pooling'],
        'classification_hidden_dim': result[
            'classification_hidden_dim'
        ],
        'offline_seconds': result['offline_seconds'],
        'online_seconds': result['online_seconds'],
        'online_ms_per_event': result['online_ms_per_event']
    }


def run_best_cv_fold(
    args, fold_no, train_data_with_ids, test_data_with_ids
):
    print(f"\n=== Fold {fold_no}/{args.num_folds}: BEST ===")
    print(f"Train Cases: {len(train_data_with_ids)}")
    print(f"Test Cases:  {len(test_data_with_ids)}")

    result = run_best_fold(args, train_data_with_ids, test_data_with_ids)
    print(
        f"  > [Fold {fold_no}] BEST: "
        f"{result['correct']}/{result['test_events']} "
        f"({result['accuracy']:.2f}%)"
    )
    print(
        f"  > [Fold {fold_no}] Stages/patterns: "
        f"{result['num_stages']}/{result['num_patterns']}"
    )
    print(
        f"  > [Fold {fold_no}] No prediction: "
        f"{result['no_prediction_events']}"
    )
    print(f"  > [Fold {fold_no}] Offline time: {result['offline_seconds']:.6f} sec")
    print(f"  > [Fold {fold_no}] Online time:  {result['online_seconds']:.6f} sec")

    return {
        'fold': fold_no,
        'method': args.experiment_method,
        'train_cases': len(train_data_with_ids),
        'test_cases': len(test_data_with_ids),
        'test_events': result['test_events'],
        'num_rules': 0,
        'num_sub_models': 0,
        'routed_events': 0,
        'main_correct': result['correct'],
        'hybrid_correct': result['correct'],
        'main_acc': result['accuracy'],
        'hybrid_acc': result['accuracy'],
        'improvement': 0.0,
        'method_correct': result['correct'],
        'method_acc': result['accuracy'],
        **{
            column: result[column]
            for column in CLASSIFICATION_METRIC_COLUMNS
        },
        'epochs_trained': 0,
        'num_attribute_features': 0,
        'best_num_stages': result['num_stages'],
        'best_stage_width_events': result['stage_width_events'],
        'best_num_patterns': result['num_patterns'],
        'best_no_prediction_events': result['no_prediction_events'],
        'best_max_pattern_size_train': args.best_max_pattern_size_train,
        'best_max_pattern_size_eval': args.best_max_pattern_size_eval,
        'best_process_stage_width_percentage': (
            args.best_process_stage_width_percentage
        ),
        'best_selection_method': args.best_selection_method,
        'best_min_freq': args.best_min_freq,
        'offline_seconds': result['offline_seconds'],
        'online_seconds': result['online_seconds'],
        'online_ms_per_event': result['online_ms_per_event']
    }


def run_fold(args, fold_no, train_data_with_ids, test_data_with_ids, global_act_to_id, log_file_path, df_log_base):
    if args.experiment_method == 'best':
        return run_best_cv_fold(
            args, fold_no, train_data_with_ids, test_data_with_ids
        )
    if args.experiment_method == 'bi_lstm':
        return run_bi_lstm_cv_fold(
            args, fold_no, train_data_with_ids, test_data_with_ids,
            global_act_to_id, df_log_base
        )
    if args.experiment_method == 'transformer_one_tr':
        return run_process_transformer_cv_fold(
            args, fold_no, train_data_with_ids, test_data_with_ids,
            global_act_to_id, df_log_base
        )
    if args.experiment_method == 'transformer_process':
        return run_original_process_transformer_cv_fold(
            args, fold_no, train_data_with_ids, test_data_with_ids,
            global_act_to_id, df_log_base
        )
    if args.experiment_method == 'transformer_switch':
        return run_switch_transformer_cv_fold(
            args, fold_no, train_data_with_ids, test_data_with_ids,
            global_act_to_id, df_log_base
        )

    fold_result_dir = os.path.join(
        args.result_dir, 'process_model', args.experiment_method,
        f'cv_fold_{fold_no:02d}'
    )
    Path(fold_result_dir).mkdir(parents=True, exist_ok=True)

    print(f"\n=== Fold {fold_no}/{args.num_folds}: Data Split ===")
    print(f"Train Cases: {len(train_data_with_ids)}")
    print(f"Test Cases:  {len(test_data_with_ids)}")

    train_instances = [trace for _, trace in train_data_with_ids]
    offline_time_sec = 0.0

    print("\n=== Generating Process Model ===")
    started_at = time.perf_counter()
    pm_gen = ProcessModelGenerator(train_instances, global_act_to_id)
    main_markov_order = args.markov_order
    trans_matrix, matrix_act_to_id, dfg_main, start_main, end_main, n_order_model = (
        pm_gen.calculate_transition_matrix(markov_order=main_markov_order)
    )
    offline_time_sec += time.perf_counter() - started_at

    if args.save_model_images:
        main_vis_path = os.path.join(fold_result_dir, 'dfg_main_model.png')
        pm4py.save_vis_dfg(dfg_main, start_main, end_main, main_vis_path)

    all_models = {}
    selected_rules = []
    df_router_train = None
    proposed_methods = {'proposed', 'proposed_case_wide'}
    if args.experiment_method in proposed_methods:
        print("\n=== Generating OOF Router Labels on Train Data ===")
        started_at = time.perf_counter()
        df_eval_results = evaluate_process_model_out_of_fold(
            train_data_with_ids,
            global_act_to_id,
            markov_order=main_markov_order,
            num_folds=args.router_label_oof_folds,
            random_state=args.random_state,
        )

        with contextlib.redirect_stdout(io.StringIO()):
            all_models, selected_rules, df_router_train = train_decision_tree_router(
                df_eval=df_eval_results,
                log_csv_path=log_file_path,
                min_support_ratio=args.min_support_ratio,
                total_train_cases=len(train_data_with_ids),
                error_threshold=args.error_threshold,
                csv_sep=',',
                verbose=False,
                min_category_frequency=args.categorical_min_frequency,
                excluded_attribute_columns=(
                    args.proposed_excluded_attribute_columns
                ),
                carry_forward_attributes=args.carry_forward_attributes
            )
        offline_time_sec += time.perf_counter() - started_at
        print(f"Selected Rules: {len(selected_rules)}")

    local_models = {}
    local_matched_points = Counter()
    case_wide_sources = {}
    started_at = time.perf_counter()
    if args.experiment_method == 'proposed':
        print("\n=== Generating Rule-Local Transition Models ===")
        if df_router_train is not None and selected_rules:
            local_models, local_matched_points = (
                build_rule_local_transition_models(
                    df_router_train,
                    all_models,
                    selected_rules,
                    markov_order=args.markov_order
                )
            )
    elif args.experiment_method == 'proposed_case_wide':
        print("\n=== Generating Case-Wide Sub-Process Models ===")
        case_wide_sources = build_case_wide_transition_models(
            selected_rules,
            train_data_with_ids,
            global_act_to_id,
            markov_order=args.markov_order
        )
    offline_time_sec += time.perf_counter() - started_at
    num_local_states = sum(len(states) for states in local_models.values())
    num_eligible_local_states = sum(
        sum(
            int(sum(counts.values()) >= args.local_transition_min_support)
            for counts in states.values()
        )
        for states in local_models.values()
    )
    if args.experiment_method == 'proposed':
        print(f"Local Models: {len(local_models)}")
        print(f"Local States: {num_local_states}")
        print(f"Eligible Local States: {num_eligible_local_states}")
        print(f"Main/Local Markov Order: {args.markov_order}")
        print(f"Local Min Support: {args.local_transition_min_support}")
    elif args.experiment_method == 'proposed_case_wide':
        print(f"Case-Wide Sub-Process Models: {len(case_wide_sources)}")
        print(f"Main/Sub-Model Markov Order: {args.markov_order}")
    elif args.experiment_method == 'single_pm':
        print(f"Main Model Markov Order: {args.markov_order}")

    sub_models = [
        {
            'rule_rank': i,
            'target_activity': rule['Activity'],
            'rule_text': rule['Rule'],
            'leaf_id': rule['Leaf_ID'],
            'matched_prediction_points': int(
                local_matched_points.get(f'sub_{i}', 0)
            )
        }
        for i, rule in enumerate(selected_rules, 1)
    ]

    id_to_act_global = {v: k for k, v in global_act_to_id.items()}

    print("\n=== Evaluating Hybrid Predictor on Test Data ===")
    online_started_at = time.perf_counter()
    df_test_eval = evaluate_pm_on_train(
        trans_matrix,
        matrix_act_to_id,
        test_data_with_ids,
        n_order_model,
        history_length=(
            args.markov_order
            if args.experiment_method in proposed_methods
            else None
        ),
        markov_order=main_markov_order
    )
    df_test_eval['log_step_index'] = df_test_eval['step_index'] - 1
    df_test_eval['case_id'] = df_test_eval['case_id'].astype(str)

    df_test_merged = pd.merge(
        df_test_eval,
        df_log_base,
        left_on=['case_id', 'log_step_index'],
        right_on=['case', 'step_index'],
        how='inner'
    )

    df_test_merged['hybrid_predicted_event'] = df_test_merged['predicted_event']
    df_test_merged['used_model'] = 'Main Model'
    routed_model_keys = assign_model_keys(
        df_test_merged, all_models, selected_rules
    )
    local_supports = []
    local_applied = []
    for idx, row in df_test_merged.iterrows():
        model_key = str(routed_model_keys.at[idx])
        prediction = ''
        support = 0
        if args.experiment_method == 'proposed':
            probabilities, support = get_rule_local_probabilities(
                local_models,
                model_key,
                row,
                args.local_transition_min_support,
                global_act_to_id,
                markov_order=args.markov_order
            )
            if probabilities is not None:
                prediction = id_to_act_global[int(np.argmax(probabilities))]
        elif args.experiment_method == 'proposed_case_wide':
            source = case_wide_sources.get(model_key)
            if source is not None:
                prediction = predict_next_activity(
                    source[0], source[1], global_act_to_id,
                    id_to_act_global, row['current_activity'],
                    row['previous_activity'],
                    activity_history=row.get('activity_history'),
                    markov_order=args.markov_order
                )
        applied = bool(prediction)
        local_supports.append(support)
        local_applied.append(applied)
        if not applied:
            continue

        df_test_merged.at[idx, 'hybrid_predicted_event'] = prediction
        rank = int(model_key.split('_')[-1])
        df_test_merged.at[idx, 'used_model'] = f"Sub-Model {rank}"

    df_test_merged['local_support'] = local_supports
    df_test_merged['local_applied'] = local_applied

    online_time_sec = time.perf_counter() - online_started_at

    if args.print_submodel_diagnostics:
        print(f"\n=== Sub-Model vs Main Model: Deep Diagnostic (Fold {fold_no}) ===")
        print(f"{'Sub-Model':<12} | {'Routed':<8} | {'Main Acc':<10} | {'Sub Acc':<10} | {'Gain'}")
        print("-" * 60)
        for sub in sub_models:
            rank = sub['rule_rank']
            subset = df_test_merged[df_test_merged['used_model'] == f"Sub-Model {rank}"]
            if len(subset) > 0:
                main_acc_sub = (subset['predicted_event'] == subset['ground_truth']).mean() * 100
                sub_acc = (subset['hybrid_predicted_event'] == subset['ground_truth']).mean() * 100
                print(f"Sub-Model {rank:<3}  | {len(subset):<8} | {main_acc_sub:<9.1f}% | {sub_acc:<9.1f}% | {sub_acc-main_acc_sub:+.1f}%")
        print("-" * 60)

    total = len(df_test_merged)
    main_correct = int((df_test_merged['predicted_event'] == df_test_merged['ground_truth']).sum())
    hybrid_correct = int((df_test_merged['hybrid_predicted_event'] == df_test_merged['ground_truth']).sum())
    routed_total = int((df_test_merged['used_model'] != 'Main Model').sum())

    main_acc = (main_correct / total) * 100 if total else 0.0
    hybrid_acc = (hybrid_correct / total) * 100 if total else 0.0
    improvement = hybrid_acc - main_acc

    if args.experiment_method in proposed_methods:
        method_correct = hybrid_correct
        method_acc = hybrid_acc
        method_predictions = df_test_merged['hybrid_predicted_event']
    else:
        method_correct = main_correct
        method_acc = main_acc
        method_predictions = df_test_merged['predicted_event']
    classification_metrics = calculate_classification_metrics(
        df_test_merged['ground_truth'], method_predictions
    )

    print(f"  > [Fold {fold_no}] Main Model: {main_correct}/{total} ({main_acc:.2f}%)")
    method_label = (
        'Proposed Local'
        if args.experiment_method == 'proposed'
        else 'Proposed Case-Wide'
        if args.experiment_method == 'proposed_case_wide'
        else 'Single PM'
    )
    print(
        f"  > [Fold {fold_no}] {method_label}: "
        f"{hybrid_correct}/{total} ({hybrid_acc:.2f}%)"
    )
    print(f"  > [Fold {fold_no}] Improvement: {improvement:+.2f}%")
    print(f"  > [Fold {fold_no}] Offline time: {offline_time_sec:.6f} sec")
    print(f"  > [Fold {fold_no}] Online time:  {online_time_sec:.6f} sec")

    return {
        'fold': fold_no,
        'method': args.experiment_method,
        'train_cases': len(train_data_with_ids),
        'test_cases': len(test_data_with_ids),
        'test_events': total,
        'num_rules': len(selected_rules),
        'num_sub_models': (
            len(local_models)
            if args.experiment_method == 'proposed'
            else len(case_wide_sources)
        ),
        'num_local_states': (
            num_local_states if args.experiment_method == 'proposed' else np.nan
        ),
        'num_eligible_local_states': (
            num_eligible_local_states
            if args.experiment_method == 'proposed'
            else np.nan
        ),
        'local_transition_min_support': (
            args.local_transition_min_support
            if args.experiment_method == 'proposed'
            else np.nan
        ),
        'markov_order': args.markov_order,
        'router_label_oof_folds': (
            args.router_label_oof_folds
            if args.experiment_method in proposed_methods
            else np.nan
        ),
        'carry_forward_attributes': (
            bool(args.carry_forward_attributes)
            if args.experiment_method in proposed_methods
            else np.nan
        ),
        'routed_events': routed_total,
        'main_correct': main_correct,
        'hybrid_correct': hybrid_correct,
        'main_acc': main_acc,
        'hybrid_acc': hybrid_acc,
        'improvement': improvement,
        'method_correct': method_correct,
        'method_acc': method_acc,
        **classification_metrics,
        'epochs_trained': np.nan,
        'num_attribute_features': np.nan,
        'offline_seconds': offline_time_sec,
        'online_seconds': online_time_sec,
        'online_ms_per_event': (online_time_sec * 1000.0) / total if total else 0.0
    }


if __name__ == '__main__':
    args = apply_command_line_overrides(Args())
    apply_dataset_specific_exclusions(args)
    if args.experiment_method not in IMPLEMENTED_METHODS:
        raise ValueError(
            f"Unknown method: {args.experiment_method}. "
            f"Choose one of: {sorted(IMPLEMENTED_METHODS)}"
        )
    log_file_path = os.path.join(args.data_dir, args.data_set)
    resolved_columns = resolve_event_log_columns(log_file_path)
    log_params = {
        'case_id_key': resolved_columns['case'],
        'activity_key': resolved_columns['event'],
        'timestamp_key': resolved_columns['time'],
    }

    Path(args.result_dir).mkdir(parents=True, exist_ok=True)

    print("=== Initialization & Data Loading ===")
    preprocessor = Preprocessor(args, log_params)
    cleaned_cases_with_ids = build_clean_cases(preprocessor)
    global_act_to_id = build_global_activity_dict(cleaned_cases_with_ids)

    # Some event logs (notably Sepsis) contain a real case ID named "NA".
    # Preserve that identifier while still treating genuinely empty cells as missing.
    df_log_base = pd.read_csv(
        log_file_path, sep=',', keep_default_na=False, na_values=['']
    )
    df_log_base = standardize_event_log_columns(df_log_base, resolved_columns)
    df_log_base = df_log_base.sort_values(
        by=['case', 'time'], kind='stable'
    )
    if (
        args.experiment_method in {'proposed', 'proposed_case_wide'}
        and args.carry_forward_attributes
    ):
        df_log_base = carry_forward_case_attributes(df_log_base)
    df_log_base['step_index'] = df_log_base.groupby('case').cumcount()
    df_log_base['case'] = df_log_base['case'].astype(str)

    print("\n=== 10-Fold Cross Validation ===")
    print(f"Dataset: {args.data_set}")
    print(f"Method: {args.experiment_method}")
    if args.experiment_method in {'proposed', 'proposed_case_wide'}:
        print(
            'Carry Forward Attributes: '
            f'{args.carry_forward_attributes}'
        )
    if args.experiment_method in {
        'proposed', 'proposed_case_wide', 'single_pm'
    }:
        print(f'Markov Order: {args.markov_order}')
    if args.experiment_method in {'proposed', 'proposed_case_wide'}:
        print(
            'Router Label OOF Folds: '
            f'{args.router_label_oof_folds}'
        )
    if args.experiment_method == 'transformer_one_tr':
        print('Transformer architecture: One-Tr')
        print(f'Use resource sequence: {args.transformer_use_resource}')
        print(
            'Use timestamp features: '
            f'{args.transformer_use_timestamp_features}'
        )
    if args.experiment_method == 'transformer_process':
        print('Transformer architecture: ProcessTransformer (2021)')
        print('Input: Activity prefixes only')
    if args.experiment_method == 'transformer_switch':
        print('Transformer architecture: Switch-Transformer PPM (2025)')
        print('Input: Activity prefixes only')
        print(f'Experts: {args.switch_transformer_num_experts} (top-1 routing)')
        print(f'Improvement profile: {args.switch_transformer_profile}')
    print(f"Total Cases: {len(cleaned_cases_with_ids)}")
    print(f"Folds: {args.num_folds}")
    print(f"Random State: {args.random_state}")

    kf = KFold(n_splits=args.num_folds, shuffle=True, random_state=args.random_state)
    fold_results = []

    for fold_no, (train_idx, test_idx) in enumerate(kf.split(cleaned_cases_with_ids), 1):
        train_data_with_ids = [cleaned_cases_with_ids[i] for i in train_idx]
        test_data_with_ids = [cleaned_cases_with_ids[i] for i in test_idx]
        fold_results.append(
            run_fold(args, fold_no, train_data_with_ids, test_data_with_ids, global_act_to_id, log_file_path, df_log_base)
        )

    df_cv = pd.DataFrame(fold_results)
    dataset_name = Path(args.data_set).stem
    dataset_result_dir = os.path.join(args.result_dir, dataset_name)
    Path(dataset_result_dir).mkdir(parents=True, exist_ok=True)

    summary_result_dir = dataset_result_dir
    if args.experiment_method in {
        'proposed', 'proposed_case_wide', 'single_pm'
    }:
        summary_result_dir = os.path.join(
            dataset_result_dir, args.experiment_method
        )
        Path(summary_result_dir).mkdir(parents=True, exist_ok=True)

    if args.experiment_method == 'proposed':
        summary_filename = (
            f'summary_{dataset_name}_proposed_local_n{args.markov_order}_'
            f'{args.error_threshold:.2f}.csv'
        )
    elif args.experiment_method == 'proposed_case_wide':
        summary_filename = (
            f'summary_{dataset_name}_proposed_case_wide_n{args.markov_order}_'
            f'{args.error_threshold:.2f}.csv'
        )
    elif args.experiment_method == 'single_pm':
        summary_filename = (
            f'summary_{dataset_name}_single_pm_n{args.markov_order}.csv'
        )
    elif args.experiment_method == 'transformer_one_tr':
        summary_filename = f'summary_{dataset_name}_one_tr.csv'
    elif args.experiment_method == 'transformer_process':
        summary_filename = f'summary_{dataset_name}_process_transformer.csv'
    elif args.experiment_method == 'transformer_switch':
        summary_filename = (
            f'summary_{dataset_name}_switch_transformer_'
            f'{args.switch_transformer_profile}.csv'
        )
    elif args.experiment_method == 'best':
        summary_filename = f'summary_{dataset_name}_best.csv'
    else:
        summary_filename = f'summary_{dataset_name}_{args.experiment_method}.csv'

    summary_path = os.path.join(summary_result_dir, summary_filename)

    total_events = df_cv['test_events'].sum()
    summary_row = {column: np.nan for column in df_cv.columns}
    summary_row.update({
        'fold': 'mean_total',
        'method': args.experiment_method,
        'test_events': total_events,
        'main_correct': df_cv['main_correct'].sum(),
        'hybrid_correct': df_cv['hybrid_correct'].sum(),
        'method_correct': df_cv['method_correct'].sum(),
        'main_acc': df_cv['main_acc'].mean(),
        'hybrid_acc': df_cv['hybrid_acc'].mean(),
        'improvement': df_cv['improvement'].mean(),
        'method_acc': df_cv['method_acc'].mean(),
        'epochs_trained': df_cv['epochs_trained'].mean(),
        'num_attribute_features': df_cv['num_attribute_features'].mean(),
        'offline_seconds': df_cv['offline_seconds'].sum(),
        'online_seconds': df_cv['online_seconds'].sum(),
        'online_ms_per_event': (
            df_cv['online_seconds'].sum() * 1000.0 / total_events if total_events else 0.0
        )
    })
    for column in CLASSIFICATION_METRIC_COLUMNS:
        summary_row[column] = df_cv[column].mean()
    if args.experiment_method in {
        'transformer_one_tr', 'transformer_process', 'transformer_switch'
    }:
        summary_row.update({
            'categorical_attributes': '|'.join(
                sorted(set(df_cv['categorical_attributes'].dropna()))
            ),
            'continuous_features': '|'.join(
                sorted(set(df_cv['continuous_features'].dropna()))
            )
        })
    if args.experiment_method == 'transformer_switch':
        summary_row.update({
            'num_experts': args.switch_transformer_num_experts,
            'switch_profile': args.switch_transformer_profile,
            'router_jitter': df_cv['router_jitter'].mean(),
            'router_z_loss': df_cv['router_z_loss'].mean(),
            'pooling': '|'.join(
                sorted(set(df_cv['pooling'].dropna()))
            ),
            'classification_hidden_dim': (
                df_cv['classification_hidden_dim'].mean()
            )
        })
    if args.experiment_method == 'best':
        summary_row.update({
            'best_num_stages': df_cv['best_num_stages'].mean(),
            'best_stage_width_events': (
                df_cv['best_stage_width_events'].mean()
            ),
            'best_num_patterns': df_cv['best_num_patterns'].mean(),
            'best_no_prediction_events': (
                df_cv['best_no_prediction_events'].sum()
            ),
            'best_max_pattern_size_train': (
                args.best_max_pattern_size_train
            ),
            'best_max_pattern_size_eval': args.best_max_pattern_size_eval,
            'best_process_stage_width_percentage': (
                args.best_process_stage_width_percentage
            ),
            'best_selection_method': args.best_selection_method,
            'best_min_freq': args.best_min_freq,
        })
    if args.experiment_method in {'proposed', 'proposed_case_wide'}:
        summary_row.update({
            'num_rules': df_cv['num_rules'].mean(),
            'num_sub_models': df_cv['num_sub_models'].mean(),
            'routed_events': df_cv['routed_events'].sum(),
            'router_label_oof_folds': args.router_label_oof_folds,
            'carry_forward_attributes': bool(
                args.carry_forward_attributes
            )
        })
    if args.experiment_method in {
        'proposed', 'proposed_case_wide', 'single_pm'
    }:
        summary_row['markov_order'] = args.markov_order
    if args.experiment_method == 'proposed':
        summary_row.update({
            'num_local_states': df_cv['num_local_states'].mean(),
            'num_eligible_local_states': (
                df_cv['num_eligible_local_states'].mean()
            ),
            'local_transition_min_support': (
                args.local_transition_min_support
            )
        })
    df_summary = pd.concat([df_cv, pd.DataFrame([summary_row])], ignore_index=True)
    df_summary.to_csv(summary_path, index=False, encoding='utf-8-sig')

    print("\n=== Cross-Validation Results by Fold ===")
    if args.experiment_method in {
        'bi_lstm', 'transformer_one_tr', 'transformer_process',
        'transformer_switch', 'best'
    }:
        result_columns = [
            'fold', 'test_events', 'method_acc',
            *CLASSIFICATION_METRIC_COLUMNS,
            'epochs_trained',
            'num_attribute_features',
            'offline_seconds', 'online_seconds'
        ]
    else:
        result_columns = [
            'fold', 'test_events', 'num_rules', 'num_local_states',
            'num_eligible_local_states', 'routed_events',
            'main_acc', 'hybrid_acc', 'improvement',
            *CLASSIFICATION_METRIC_COLUMNS,
            'offline_seconds', 'online_seconds'
        ]
    print(df_cv[result_columns].to_string(index=False, float_format=lambda x: f"{x:.6f}"))

    print("\n=== Cross-Validation Summary ===")
    if args.experiment_method in {
        'bi_lstm', 'transformer_one_tr', 'transformer_process',
        'transformer_switch', 'best'
    }:
        method_label = {
            'bi_lstm': 'Bi-LSTM',
            'transformer_one_tr': 'One-Tr',
            'transformer_process': 'ProcessTransformer',
            'transformer_switch': 'Switch-Transformer',
            'best': 'BEST'
        }[args.experiment_method]
        accuracy_columns = [('method_acc', method_label)]
    else:
        proposed_label = (
            'Proposed Local'
            if args.experiment_method == 'proposed'
            else 'Proposed Case-Wide'
            if args.experiment_method == 'proposed_case_wide'
            else 'Single PM'
        )
        accuracy_columns = [
            ('main_acc', 'Main Model'),
            ('hybrid_acc', proposed_label),
            ('improvement', 'Improvement')
        ]
    for col, label in accuracy_columns:
        mean_val = df_cv[col].mean()
        std_val = df_cv[col].std(ddof=1)
        print(f"{label:<12}: {mean_val:.2f}% ± {std_val:.2f}%")

    print("\n=== Classification Metrics (fold mean ± std) ===")
    metric_labels = {
        'precision': 'Precision (weighted)',
        'recall': 'Recall (weighted)',
        'f1': 'F1 (weighted)',
        'precision_macro': 'Precision (macro)',
        'recall_macro': 'Recall (macro)',
        'f1_macro': 'F1 (macro)',
    }
    for column in CLASSIFICATION_METRIC_COLUMNS:
        mean_val = df_cv[column].mean()
        std_val = df_cv[column].std(ddof=1)
        print(
            f"{metric_labels[column]:<22}: "
            f"{mean_val:.2f}% ± {std_val:.2f}%"
        )

    pooled_main_acc = (df_cv['main_correct'].sum() / total_events) * 100 if total_events else 0.0
    pooled_hybrid_acc = (df_cv['hybrid_correct'].sum() / total_events) * 100 if total_events else 0.0
    pooled_method_acc = (df_cv['method_correct'].sum() / total_events) * 100 if total_events else 0.0
    print("\n=== Pooled Accuracy Across All Folds ===")
    if args.experiment_method == 'bi_lstm':
        print(f"Bi-LSTM     : {pooled_method_acc:.2f}%")
    elif args.experiment_method == 'transformer_one_tr':
        print(f"One-Tr      : {pooled_method_acc:.2f}%")
    elif args.experiment_method == 'transformer_process':
        print(f"ProcessTransformer: {pooled_method_acc:.2f}%")
    elif args.experiment_method == 'transformer_switch':
        print(f"Switch-Transformer: {pooled_method_acc:.2f}%")
    elif args.experiment_method == 'best':
        print(f"BEST         : {pooled_method_acc:.2f}%")
    else:
        proposed_label = (
            'Proposed Local'
            if args.experiment_method == 'proposed'
            else 'Proposed Case-Wide'
            if args.experiment_method == 'proposed_case_wide'
            else 'Single PM'
        )
        print(f"Main Model  : {pooled_main_acc:.2f}%")
        print(f"{proposed_label}: {pooled_hybrid_acc:.2f}%")
        print(f"Improvement : {pooled_hybrid_acc - pooled_main_acc:+.2f}%")
    print(f"Offline time: {df_cv['offline_seconds'].sum():.6f} sec (total)")
    print(f"Online time : {df_cv['online_seconds'].sum():.6f} sec (total)")
    print(
        f"Online/event: {df_cv['online_seconds'].sum() * 1000.0 / total_events:.6f} ms"
        if total_events else "Online/event: 0.000000 ms"
    )
    print(f"Results saved to: {summary_path}")
