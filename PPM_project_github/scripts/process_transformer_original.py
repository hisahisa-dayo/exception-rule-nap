"""Original ProcessTransformer baseline for next-activity prediction.

This module follows Bukhsh, Saeed, and Dijkman (2021) and its public
implementation: activity-prefix tokens only, learned token and positional
embeddings, one Transformer block, global average pooling, and a Dense(64)
classification head.
"""

import gc
import time

import numpy as np

from bi_lstm import _split_training_cases
from pm_evaluator import calculate_classification_metrics


def _make_prefix_sequence_class(tf):
    """Create all activity prefixes using the official pre-padding scheme."""

    class ProcessTransformerPrefixSequence(tf.keras.utils.Sequence):
        def __init__(
            self, traces, activity_to_id, max_length, batch_size,
            shuffle=False, random_state=42
        ):
            super().__init__()
            self.traces = traces
            self.activity_to_id = activity_to_id
            self.max_length = max_length
            self.batch_size = batch_size
            self.shuffle = shuffle
            self.rng = np.random.default_rng(random_state)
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
            tokens = np.zeros(
                (len(sample_ids), self.max_length), dtype=np.int32
            )
            labels = np.empty(len(sample_ids), dtype=np.int32)

            for row, sample_id in enumerate(sample_ids):
                trace_index, next_index = self.samples[sample_id]
                trace = self.traces[trace_index]
                prefix = trace[max(0, next_index - self.max_length):next_index]
                prefix_tokens = np.fromiter(
                    (
                        self.activity_to_id[activity] + 2
                        for activity in prefix
                    ),
                    dtype=np.int32,
                    count=len(prefix)
                )
                # tf.keras.preprocessing.sequence.pad_sequences used by the
                # official code pre-pads prefixes with token 0.
                tokens[row, -len(prefix_tokens):] = prefix_tokens
                labels[row] = self.activity_to_id[trace[next_index]]

            return tokens, labels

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

    return ProcessTransformerPrefixSequence


def _build_original_process_transformer(
    tf, args, max_length, num_activities
):
    """Build the next-activity architecture from the authors' public code."""

    class TokenAndPositionEmbedding(tf.keras.layers.Layer):
        def __init__(self):
            super().__init__(name='token_and_position_embedding')
            # Token 0 is [PAD], token 1 is [UNK], activities start at 2.
            self.token_embedding = tf.keras.layers.Embedding(
                input_dim=num_activities + 2,
                output_dim=args.process_transformer_embedding_dim
            )
            self.position_embedding = tf.keras.layers.Embedding(
                input_dim=max_length,
                output_dim=args.process_transformer_embedding_dim
            )

        def call(self, tokens):
            positions = tf.range(start=0, limit=tf.shape(tokens)[-1], delta=1)
            return (
                self.token_embedding(tokens)
                + self.position_embedding(positions)
            )

    class TransformerBlock(tf.keras.layers.Layer):
        def __init__(self):
            super().__init__(name='transformer_block')
            embed_dim = args.process_transformer_embedding_dim
            self.attention = tf.keras.layers.MultiHeadAttention(
                num_heads=args.process_transformer_num_heads,
                key_dim=embed_dim
            )
            self.feed_forward = tf.keras.Sequential(
                [
                    tf.keras.layers.Dense(
                        args.process_transformer_ff_dim,
                        activation='relu'
                    ),
                    tf.keras.layers.Dense(embed_dim)
                ],
                name='feed_forward_network'
            )
            self.norm_a = tf.keras.layers.LayerNormalization(epsilon=1e-6)
            self.norm_b = tf.keras.layers.LayerNormalization(epsilon=1e-6)
            self.dropout_a = tf.keras.layers.Dropout(
                args.process_transformer_dropout
            )
            self.dropout_b = tf.keras.layers.Dropout(
                args.process_transformer_dropout
            )

        def call(self, inputs, training=None):
            attention_output = self.attention(inputs, inputs)
            attention_output = self.dropout_a(
                attention_output, training=training
            )
            normalized = self.norm_a(inputs + attention_output)
            feed_forward_output = self.feed_forward(normalized)
            feed_forward_output = self.dropout_b(
                feed_forward_output, training=training
            )
            return self.norm_b(normalized + feed_forward_output)

    inputs = tf.keras.layers.Input(
        shape=(max_length,), dtype='int32', name='activity_prefix'
    )
    x = TokenAndPositionEmbedding()(inputs)
    x = TransformerBlock()(x)
    # Deliberately unmasked: this matches the authors' released model.
    x = tf.keras.layers.GlobalAveragePooling1D(name='global_average_pooling')(x)
    x = tf.keras.layers.Dropout(
        args.process_transformer_dropout, name='pooling_dropout'
    )(x)
    x = tf.keras.layers.Dense(
        64, activation='relu', name='classification_hidden'
    )(x)
    x = tf.keras.layers.Dropout(
        args.process_transformer_dropout, name='classification_dropout'
    )(x)
    outputs = tf.keras.layers.Dense(
        num_activities, activation='linear', name='next_activity_logits'
    )(x)
    return tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name='original_process_transformer'
    )


def run_original_process_transformer_fold(
    args, train_data_with_ids, test_data_with_ids, activity_to_id, df_log=None
):
    """Train and evaluate one case-level cross-validation fold."""
    del df_log
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            'ProcessTransformer requires TensorFlow compatible with the '
            'active Python environment.'
        ) from exc

    if not train_data_with_ids:
        raise ValueError('ProcessTransformer received an empty training fold.')

    offline_started_at = time.perf_counter()
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.random_state)

    fitting_records, validation_records = _split_training_cases(
        train_data_with_ids,
        args.process_transformer_validation_split,
        args.random_state
    )
    train_traces = [trace for _, trace in train_data_with_ids]
    fitting_traces = [trace for _, trace in fitting_records]
    validation_traces = [trace for _, trace in validation_records]
    test_traces = [trace for _, trace in test_data_with_ids]
    max_length = max(len(trace) - 1 for trace in train_traces)

    PrefixSequence = _make_prefix_sequence_class(tf)

    def make_sequence(traces, shuffle):
        return PrefixSequence(
            traces,
            activity_to_id,
            max_length,
            args.process_transformer_batch_size,
            shuffle=shuffle,
            random_state=args.random_state
        )

    train_sequence = make_sequence(fitting_traces, True)
    validation_data = None
    monitor = 'loss'
    if validation_traces:
        validation_data = make_sequence(validation_traces, False)
        monitor = 'val_loss'

    model = _build_original_process_transformer(
        tf, args, max_length, len(activity_to_id)
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=args.process_transformer_learning_rate
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy()]
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor=monitor,
        patience=args.process_transformer_patience,
        min_delta=args.process_transformer_min_delta,
        mode='min',
        restore_best_weights=True,
        verbose=0
    )
    history = model.fit(
        train_sequence,
        validation_data=validation_data,
        epochs=args.process_transformer_epochs,
        callbacks=[early_stopping],
        verbose=args.process_transformer_verbose
    )
    offline_seconds = time.perf_counter() - offline_started_at

    online_started_at = time.perf_counter()
    test_sequence = make_sequence(test_traces, False)
    test_labels = test_sequence.labels_in_prediction_order()
    logits = model.predict(test_sequence, verbose=0)
    predictions = np.argmax(logits, axis=1)
    online_seconds = time.perf_counter() - online_started_at

    total = int(test_labels.size)
    correct = int(np.sum(predictions == test_labels))
    classification_metrics = calculate_classification_metrics(
        test_labels, predictions
    )
    result = {
        'test_events': total,
        'correct': correct,
        'accuracy': (correct / total) * 100.0 if total else 0.0,
        **classification_metrics,
        'offline_seconds': offline_seconds,
        'online_seconds': online_seconds,
        'online_ms_per_event': (
            (online_seconds * 1000.0) / total if total else 0.0
        ),
        'epochs_trained': len(history.history['loss']),
        'num_attribute_features': 0,
        'categorical_attributes': 'activity',
        'continuous_features': ''
    }

    del model, train_sequence, validation_data, test_sequence, logits
    tf.keras.backend.clear_session()
    gc.collect()
    return result
