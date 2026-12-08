"""One-Tr multi-attribute Transformer for next-activity prediction.

Categorical inputs follow Rivera Lazo and Nanculef (2022): activity and
resource token sequences are concatenated before one Transformer encoder.
Optional continuous features use a feed-forward branch and late fusion.
"""

import gc
import time

import numpy as np
import pandas as pd

from attribute_filter import is_excluded_attribute
from bi_lstm import _split_training_cases
from pm_evaluator import calculate_classification_metrics


TIME_FEATURE_NAMES = (
    'time_since_previous',
    'time_since_two_events_before',
    'time_since_case_start'
)


def _first_existing_column(frame, aliases, excluded_columns):
    excluded = {str(column).lower() for column in excluded_columns}
    columns_by_lower = {str(column).lower(): column for column in frame.columns}
    for alias in aliases:
        column = columns_by_lower.get(str(alias).lower())
        if column is not None and str(column).lower() not in excluded:
            return column
    return None


def _selected_one_tr_columns(frame, args):
    """Select the paper's A+R input plus explicitly requested attributes."""
    excluded = args.bi_lstm_excluded_attribute_columns
    categorical_columns = []
    if args.transformer_use_resource:
        resource_column = _first_existing_column(
            frame, args.transformer_resource_column_aliases, excluded
        )
        if resource_column is not None:
            categorical_columns.append(resource_column)

    for column in args.transformer_additional_categorical_columns:
        if (
            column in frame.columns
            and column not in categorical_columns
            and not is_excluded_attribute(column, excluded)
        ):
            categorical_columns.append(column)

    numeric_columns = []
    for column in args.transformer_additional_numeric_columns:
        if (
            column in frame.columns
            and column not in numeric_columns
            and not is_excluded_attribute(column, excluded)
        ):
            numeric_columns.append(column)
    return categorical_columns, numeric_columns


def _normalise_category_values(series):
    return series.fillna('__MISSING__').astype(str)


def _fit_categorical_token_encoder(
    train_rows, categorical_columns, activity_to_id, min_frequency
):
    """Build disjoint token namespaces using training rows only."""
    next_token = len(activity_to_id) + 1  # zero is padding
    encoders = {}
    for column in categorical_columns:
        values = _normalise_category_values(train_rows[column])
        counts = values.value_counts(dropna=False)
        frequent = sorted(
            str(value)
            for value, count in counts.items()
            if count > min_frequency
        )
        vocabulary = ['__MISSING__', '__OTHER__']
        vocabulary.extend(
            value for value in frequent if value not in vocabulary
        )
        mapping = {
            value: next_token + offset
            for offset, value in enumerate(vocabulary)
        }
        next_token += len(vocabulary)
        encoders[column] = {
            'mapping': mapping,
            'other_token': mapping['__OTHER__']
        }
    return encoders, next_token - 1


def _transform_categorical_tokens(log, columns, encoders):
    if not columns:
        return np.zeros((len(log), 0), dtype=np.int32)
    encoded = np.zeros((len(log), len(columns)), dtype=np.int32)
    for column_index, column in enumerate(columns):
        values = _normalise_category_values(log[column])
        encoder = encoders[column]
        mapping = encoder['mapping']
        other_token = encoder['other_token']
        encoded[:, column_index] = np.fromiter(
            (mapping.get(value, other_token) for value in values),
            dtype=np.int32,
            count=len(values)
        )
    return encoded


def _timestamp_features(log):
    timestamps = pd.to_datetime(log['time'], errors='coerce', utc=True)
    result = pd.DataFrame(index=log.index, columns=TIME_FEATURE_NAMES, dtype=float)
    for _, positions in log.groupby('case', sort=False).indices.items():
        positions = np.asarray(positions)
        case_times = timestamps.iloc[positions].reset_index(drop=True)
        previous = case_times.diff(1).dt.total_seconds()
        two_events = (case_times - case_times.shift(2)).dt.total_seconds()
        elapsed = (case_times - case_times.iloc[0]).dt.total_seconds()
        result.iloc[positions, 0] = previous.fillna(0.0).to_numpy()
        result.iloc[positions, 1] = two_events.fillna(0.0).to_numpy()
        result.iloc[positions, 2] = elapsed.fillna(0.0).to_numpy()
    return result


def _fit_continuous_encoder(train_indices, continuous_frame):
    train_values = continuous_frame.loc[train_indices]
    medians = train_values.median(numeric_only=True).fillna(0.0)
    filled = train_values.fillna(medians).astype(float)
    means = filled.mean().fillna(0.0)
    stds = filled.std(ddof=0).replace(0.0, 1.0).fillna(1.0)
    return {'medians': medians, 'means': means, 'stds': stds}


def _transform_continuous(continuous_frame, encoder):
    values = continuous_frame.fillna(encoder['medians']).astype(float)
    values = (values - encoder['means']) / encoder['stds']
    return values.to_numpy(dtype=np.float32)


def _prepare_one_tr_sequences(
    args, df_log, train_records, test_records, activity_to_id
):
    """Fit One-Tr encoders on training cases and align rows with traces."""
    log = df_log.copy()
    log['case'] = log['case'].astype(str)
    log = log[~log['event'].isin(['!', '_END_'])].copy()
    log = log.reset_index(drop=True)
    train_case_ids = {str(case_id) for case_id, _ in train_records}
    train_rows = log[log['case'].isin(train_case_ids)]

    categorical_columns, numeric_columns = _selected_one_tr_columns(log, args)
    categorical_encoders, max_token_id = _fit_categorical_token_encoder(
        train_rows,
        categorical_columns,
        activity_to_id,
        args.categorical_min_frequency
    )
    categorical_all = _transform_categorical_tokens(
        log, categorical_columns, categorical_encoders
    )

    continuous_parts = []
    if numeric_columns:
        continuous_parts.append(
            log[numeric_columns].apply(pd.to_numeric, errors='coerce')
        )
    if args.transformer_use_timestamp_features:
        continuous_parts.append(_timestamp_features(log))

    if continuous_parts:
        continuous_frame = pd.concat(continuous_parts, axis=1)
        continuous_encoder = _fit_continuous_encoder(
            train_rows.index, continuous_frame
        )
        continuous_all = _transform_continuous(
            continuous_frame, continuous_encoder
        )
        continuous_names = list(continuous_frame.columns)
    else:
        continuous_all = np.zeros((len(log), 0), dtype=np.float32)
        continuous_names = []

    categorical_by_case = {}
    continuous_by_case = {}
    for case_id, positions in log.groupby('case', sort=False).indices.items():
        positions = np.asarray(positions)
        categorical_by_case[case_id] = categorical_all[positions]
        continuous_by_case[case_id] = continuous_all[positions]

    def sequences_for(records):
        categorical_sequences = []
        continuous_sequences = []
        for case_id, trace in records:
            key = str(case_id)
            categorical = categorical_by_case.get(key)
            continuous = continuous_by_case.get(key)
            if categorical is None or len(categorical) != len(trace):
                raise ValueError(
                    'One-Tr attribute rows do not match trace length for '
                    f'case {case_id}: rows='
                    f'{0 if categorical is None else len(categorical)}, '
                    f'trace={len(trace)}'
                )
            categorical_sequences.append(categorical)
            continuous_sequences.append(continuous)
        return categorical_sequences, continuous_sequences

    train_sequences = sequences_for(train_records)
    test_sequences = sequences_for(test_records)
    metadata = {
        'categorical_columns': categorical_columns,
        'continuous_columns': continuous_names,
        'num_categorical_attributes': len(categorical_columns),
        'num_continuous_features': len(continuous_names),
        'vocab_size': max_token_id,
        'num_attribute_features': (
            len(categorical_columns) + len(continuous_names)
        )
    }
    return train_sequences, test_sequences, metadata


def _make_prefix_sequence_class(tf):
    """Create paper-style concatenated token prefixes one batch at a time."""

    class OneTrPrefixSequence(tf.keras.utils.Sequence):
        def __init__(
            self, traces, activity_to_id, max_length,
            categorical_sequences, continuous_sequences,
            num_categorical_attributes, num_continuous_features,
            batch_size, shuffle=False, random_state=42
        ):
            super().__init__()
            self.traces = traces
            self.activity_to_id = activity_to_id
            self.max_length = max_length
            self.categorical_sequences = categorical_sequences
            self.continuous_sequences = continuous_sequences
            self.num_categorical_attributes = num_categorical_attributes
            self.num_continuous_features = num_continuous_features
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.rng = np.random.default_rng(random_state)
            self.combined_length = max_length * (
                1 + num_categorical_attributes
            )
            self.samples = np.asarray(
                [
                    (trace_index, next_index)
                    for trace_index, trace in enumerate(traces)
                    for next_index in range(1, len(trace))
                ],
                dtype=np.int32
            ).reshape(-1, 2)
            self.order = np.arange(len(self.samples), dtype=np.int32)
            self.on_epoch_end()

        def __len__(self):
            return (len(self.samples) + self.batch_size - 1) // self.batch_size

        def __getitem__(self, batch_index):
            start = batch_index * self.batch_size
            sample_ids = self.order[start:start + self.batch_size]
            categorical_tokens = np.zeros(
                (len(sample_ids), self.combined_length), dtype=np.int32
            )
            continuous_features = np.zeros(
                (
                    len(sample_ids), self.max_length,
                    self.num_continuous_features
                ),
                dtype=np.float32
            )
            labels = np.empty(len(sample_ids), dtype=np.int32)

            for row, sample_id in enumerate(sample_ids):
                trace_index, next_index = self.samples[sample_id]
                trace = self.traces[trace_index]
                prefix_start = max(0, int(next_index) - self.max_length)
                prefix = trace[prefix_start:next_index]
                prefix_length = len(prefix)
                categorical_tokens[row, :prefix_length] = np.fromiter(
                    (
                        self.activity_to_id[activity] + 1
                        for activity in prefix
                    ),
                    dtype=np.int32,
                    count=prefix_length
                )

                attribute_prefix = self.categorical_sequences[trace_index][
                    prefix_start:next_index
                ]
                for attribute_index in range(
                    self.num_categorical_attributes
                ):
                    segment_start = (
                        attribute_index + 1
                    ) * self.max_length
                    categorical_tokens[
                        row,
                        segment_start:segment_start + prefix_length
                    ] = attribute_prefix[:, attribute_index]

                if self.num_continuous_features:
                    continuous_features[row, :prefix_length] = (
                        self.continuous_sequences[trace_index][
                            prefix_start:next_index
                        ]
                    )
                labels[row] = self.activity_to_id[trace[next_index]]

            inputs = {'categorical_tokens': categorical_tokens}
            if self.num_continuous_features:
                inputs['continuous_features'] = continuous_features
            return inputs, labels

        def on_epoch_end(self):
            if self.shuffle:
                self.rng.shuffle(self.order)

        def labels_in_prediction_order(self):
            return np.asarray(
                [
                    self.activity_to_id[self.traces[trace_index][next_index]]
                    for trace_index, next_index in self.samples
                ],
                dtype=np.int32
            )

    return OneTrPrefixSequence


def _sinusoidal_position_encoding(length, dimension):
    positions = np.arange(length, dtype=np.float32)[:, None]
    dimensions = np.arange(dimension, dtype=np.float32)[None, :]
    angle_rates = np.power(
        10000.0,
        -(2.0 * np.floor(dimensions / 2.0)) / float(dimension)
    )
    angles = positions * angle_rates
    encoding = np.zeros((length, dimension), dtype=np.float32)
    encoding[:, 0::2] = np.sin(angles[:, 0::2])
    encoding[:, 1::2] = np.cos(angles[:, 1::2])
    return encoding


def _masked_average(tf, values, mask, output_dimension, name):
    return tf.keras.layers.Lambda(
        lambda tensors: (
            tf.reduce_sum(
                tensors[0] * tf.cast(
                    tensors[1][:, :, None], tensors[0].dtype
                ),
                axis=1
            )
            / tf.maximum(
                tf.reduce_sum(
                    tf.cast(
                        tensors[1][:, :, None], tensors[0].dtype
                    ),
                    axis=1
                ),
                tf.constant(1.0, dtype=tensors[0].dtype)
            )
        ),
        output_shape=(output_dimension,),
        name=name
    )([values, mask])


def _build_model(
    tf, args, max_length, num_activities, vocab_size,
    num_categorical_attributes, num_continuous_features
):
    """Build One-Tr: early categorical fusion and late continuous fusion."""
    embed_dim = args.transformer_embedding_dim
    combined_length = max_length * (1 + num_categorical_attributes)
    categorical_tokens = tf.keras.layers.Input(
        shape=(combined_length,), dtype='int32', name='categorical_tokens'
    )
    token_embedding = tf.keras.layers.Embedding(
        input_dim=vocab_size + 1,
        output_dim=embed_dim,
        mask_zero=True,
        name='categorical_token_embedding'
    )(categorical_tokens)

    position_ids = tf.keras.layers.Lambda(
        lambda tokens: tf.tile(
            tf.range(tf.shape(tokens)[1])[None, :],
            [tf.shape(tokens)[0], 1]
        ),
        output_shape=(combined_length,),
        name='position_ids'
    )(categorical_tokens)
    position_embedding = tf.keras.layers.Embedding(
        input_dim=combined_length,
        output_dim=embed_dim,
        embeddings_initializer=tf.keras.initializers.Constant(
            _sinusoidal_position_encoding(combined_length, embed_dim)
        ),
        trainable=False,
        name='sinusoidal_position_encoding'
    )(position_ids)
    x = tf.keras.layers.Add(name='add_position_encoding')(
        [token_embedding, position_embedding]
    )

    valid_positions = tf.keras.layers.Lambda(
        lambda tokens: tf.not_equal(tokens, 0),
        output_shape=(combined_length,),
        dtype='bool',
        name='valid_token_mask'
    )(categorical_tokens)
    attention_mask = tf.keras.layers.Lambda(
        lambda valid: tf.logical_and(
            valid[:, :, None], valid[:, None, :]
        ),
        output_shape=(combined_length, combined_length),
        dtype='bool',
        name='self_attention_mask'
    )(valid_positions)

    attention_output = tf.keras.layers.MultiHeadAttention(
        num_heads=args.transformer_num_heads,
        key_dim=args.transformer_key_dim,
        dropout=0.0,
        name='multi_head_attention'
    )(x, x, attention_mask=attention_mask)
    attention_output = tf.keras.layers.Dropout(
        args.transformer_dropout, name='attention_dropout'
    )(attention_output)
    x = tf.keras.layers.Add(name='attention_residual')([x, attention_output])
    x = tf.keras.layers.LayerNormalization(
        epsilon=1e-6, name='attention_layer_norm'
    )(x)

    feed_forward = tf.keras.Sequential(
        [
            tf.keras.layers.Dense(
                args.transformer_ff_dim, activation='relu'
            ),
            tf.keras.layers.Dense(embed_dim)
        ],
        name='feed_forward_network'
    )(x)
    feed_forward = tf.keras.layers.Dropout(
        args.transformer_dropout, name='feed_forward_dropout'
    )(feed_forward)
    x = tf.keras.layers.Add(name='feed_forward_residual')([x, feed_forward])
    x = tf.keras.layers.LayerNormalization(
        epsilon=1e-6, name='feed_forward_layer_norm'
    )(x)
    pooled = _masked_average(
        tf, x, valid_positions, embed_dim,
        name='categorical_global_average_pooling'
    )

    model_inputs = [categorical_tokens]
    if num_continuous_features:
        continuous_features = tf.keras.layers.Input(
            shape=(max_length, num_continuous_features),
            dtype='float32',
            name='continuous_features'
        )
        event_valid_positions = tf.keras.layers.Lambda(
            lambda tokens: tf.not_equal(tokens[:, :max_length], 0),
            output_shape=(max_length,),
            dtype='bool',
            name='continuous_valid_mask'
        )(categorical_tokens)
        continuous_encoded = tf.keras.layers.Dense(
            embed_dim,
            activation='relu',
            name='continuous_feed_forward'
        )(continuous_features)
        continuous_pooled = _masked_average(
            tf,
            continuous_encoded,
            event_valid_positions,
            embed_dim,
            name='continuous_global_average_pooling'
        )
        pooled = tf.keras.layers.Concatenate(
            name='late_continuous_fusion'
        )([pooled, continuous_pooled])
        model_inputs.append(continuous_features)

    pooled = tf.keras.layers.Dropout(
        args.transformer_dropout, name='pooling_dropout'
    )(pooled)
    pooled = tf.keras.layers.Dense(
        64, activation='relu', name='classification_hidden'
    )(pooled)
    pooled = tf.keras.layers.Dropout(
        args.transformer_dropout, name='classification_dropout'
    )(pooled)
    outputs = tf.keras.layers.Dense(
        num_activities, activation='linear', name='next_activity_logits'
    )(pooled)
    return tf.keras.Model(
        inputs=model_inputs,
        outputs=outputs,
        name='one_tr_process_transformer'
    )


def run_process_transformer_fold(
    args, train_data_with_ids, test_data_with_ids, activity_to_id, df_log
):
    """Train and evaluate one One-Tr case-level cross-validation fold."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            'One-Tr requires TensorFlow compatible with the active Python '
            'environment.'
        ) from exc

    train_traces = [trace for _, trace in train_data_with_ids]
    test_traces = [trace for _, trace in test_data_with_ids]
    if not train_traces:
        raise ValueError('One-Tr received an empty training fold.')

    offline_started_at = time.perf_counter()
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.random_state)

    fitting_records, validation_records = _split_training_cases(
        train_data_with_ids,
        args.transformer_validation_split,
        args.random_state
    )
    (all_train_categorical, all_train_continuous), (
        test_categorical, test_continuous
    ), metadata = _prepare_one_tr_sequences(
        args,
        df_log,
        train_data_with_ids,
        test_data_with_ids,
        activity_to_id
    )
    attributes_by_case = {
        str(case_id): (categorical, continuous)
        for (case_id, _), categorical, continuous in zip(
            train_data_with_ids,
            all_train_categorical,
            all_train_continuous
        )
    }
    fitting_traces = [trace for _, trace in fitting_records]
    validation_traces = [trace for _, trace in validation_records]
    fitting_categorical = [
        attributes_by_case[str(case_id)][0]
        for case_id, _ in fitting_records
    ]
    fitting_continuous = [
        attributes_by_case[str(case_id)][1]
        for case_id, _ in fitting_records
    ]
    validation_categorical = [
        attributes_by_case[str(case_id)][0]
        for case_id, _ in validation_records
    ]
    validation_continuous = [
        attributes_by_case[str(case_id)][1]
        for case_id, _ in validation_records
    ]
    max_length = max(len(trace) - 1 for trace in train_traces)

    PrefixSequence = _make_prefix_sequence_class(tf)

    def make_sequence(records_traces, categorical, continuous, shuffle):
        return PrefixSequence(
            records_traces,
            activity_to_id,
            max_length,
            categorical,
            continuous,
            metadata['num_categorical_attributes'],
            metadata['num_continuous_features'],
            args.transformer_batch_size,
            shuffle=shuffle,
            random_state=args.random_state
        )

    train_sequence = make_sequence(
        fitting_traces, fitting_categorical, fitting_continuous, True
    )
    validation_data = None
    monitor = 'loss'
    if validation_traces:
        validation_data = make_sequence(
            validation_traces,
            validation_categorical,
            validation_continuous,
            False
        )
        monitor = 'val_loss'

    model = _build_model(
        tf,
        args,
        max_length,
        len(activity_to_id),
        metadata['vocab_size'],
        metadata['num_categorical_attributes'],
        metadata['num_continuous_features']
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=args.transformer_learning_rate
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor=monitor,
        patience=args.transformer_patience,
        min_delta=args.transformer_min_delta,
        mode='min',
        restore_best_weights=True,
        verbose=0
    )
    history = model.fit(
        train_sequence,
        validation_data=validation_data,
        epochs=args.transformer_epochs,
        callbacks=[early_stopping],
        verbose=args.transformer_verbose
    )
    offline_seconds = time.perf_counter() - offline_started_at

    online_started_at = time.perf_counter()
    test_sequence = make_sequence(
        test_traces, test_categorical, test_continuous, False
    )
    test_labels = test_sequence.labels_in_prediction_order()
    logits = model.predict(test_sequence, verbose=0)
    predictions = np.argmax(logits, axis=1)
    online_seconds = time.perf_counter() - online_started_at

    total = int(test_labels.size)
    correct = int(np.sum(predictions == test_labels))
    accuracy = (correct / total) * 100.0 if total else 0.0
    classification_metrics = calculate_classification_metrics(
        test_labels, predictions
    )
    result = {
        'test_events': total,
        'correct': correct,
        'accuracy': accuracy,
        **classification_metrics,
        'offline_seconds': offline_seconds,
        'online_seconds': online_seconds,
        'online_ms_per_event': (
            (online_seconds * 1000.0) / total if total else 0.0
        ),
        'epochs_trained': len(history.history['loss']),
        'num_attribute_features': metadata['num_attribute_features'],
        'categorical_attributes': '|'.join(metadata['categorical_columns']),
        'continuous_features': '|'.join(metadata['continuous_columns'])
    }

    del model, train_sequence, validation_data, test_sequence, logits
    tf.keras.backend.clear_session()
    gc.collect()
    return result
