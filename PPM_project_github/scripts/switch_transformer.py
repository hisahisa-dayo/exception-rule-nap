"""Switch-Transformer baseline for next-activity prediction.

This is a reproducibility implementation of Nguyen, Pham, and Kim (2025),
"Next process-activity prediction using Switch-Transformer".  The paper does
not publish its source code, so only choices stated in the paper are treated
as paper specifications: activity-only prefixes, right padding, embedding and
expert hidden size 32, four attention heads, six experts, dropout 0.1, Adam
with learning rate 0.001, and at most 100 epochs.

The paper leaves the router capacity, auxiliary-loss coefficient, pooling,
and classification head unspecified.  This implementation therefore offers
four controlled ablation profiles around the same paper-defined core:
``baseline`` reproduces the original local implementation; ``stable_router``
adds standard Switch-router jitter and z-loss; ``contextual_head`` combines
the last valid token with masked-average pooling and uses a Dense(64) head;
and ``combined`` enables both improvements.  All profiles retain activity-only
input, top-1 routing, six experts, and no token dropping.  The surrounding
experiment keeps this project's case-level 10-fold
split and early-stopping policy so that the comparison does not leak prefixes
from one case across train and test folds.
"""

import gc
import time

import numpy as np

from bi_lstm import _split_training_cases
from pm_evaluator import calculate_classification_metrics


def _make_prefix_sequence_class(tf):
    """Create every next-activity prefix with the paper's right padding."""

    class SwitchTransformerPrefixSequence(tf.keras.utils.Sequence):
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
                prefix = trace[:next_index][-self.max_length:]
                prefix_tokens = np.fromiter(
                    (
                        self.activity_to_id[activity] + 1
                        for activity in prefix
                    ),
                    dtype=np.int32,
                    count=len(prefix)
                )
                # Algorithm 1 in the paper shows post/right padding.
                tokens[row, :len(prefix_tokens)] = prefix_tokens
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

    return SwitchTransformerPrefixSequence


def _build_switch_transformer(tf, args, max_length, num_activities):
    """Build one attention block whose dense FFN is replaced by top-1 MoE."""

    profile = args.switch_transformer_profile
    use_router_stabilization = profile in {'stable_router', 'combined'}
    use_contextual_head = profile in {'contextual_head', 'combined'}

    class TokenAndPositionEmbedding(tf.keras.layers.Layer):
        def __init__(self):
            super().__init__(name='token_and_position_embedding')
            embedding_dim = args.switch_transformer_embedding_dim
            # Token 0 is PAD; activity identifiers begin at 1.
            self.token_embedding = tf.keras.layers.Embedding(
                input_dim=num_activities + 1,
                output_dim=embedding_dim
            )
            self.position_embedding = tf.keras.layers.Embedding(
                input_dim=max_length,
                output_dim=embedding_dim
            )

        def call(self, tokens):
            positions = tf.range(start=0, limit=tf.shape(tokens)[-1], delta=1)
            return self.token_embedding(tokens) + self.position_embedding(positions)

    class TopOneSwitchFeedForward(tf.keras.layers.Layer):
        """Token-level top-1 router with the standard load-balancing loss."""

        def __init__(self):
            super().__init__(name='top_one_switch_feed_forward')
            self.num_experts = args.switch_transformer_num_experts
            self.router = tf.keras.layers.Dense(
                self.num_experts, name='router'
            )
            self.experts = [
                tf.keras.Sequential(
                    [
                        tf.keras.layers.Dense(
                            args.switch_transformer_ff_dim,
                            activation='relu'
                        ),
                        tf.keras.layers.Dense(
                            args.switch_transformer_embedding_dim
                        )
                    ],
                    name=f'expert_{expert_index + 1}'
                )
                for expert_index in range(self.num_experts)
            ]

        def call(self, inputs, valid_mask, training=None):
            router_inputs = inputs
            if use_router_stabilization:
                jitter = args.switch_transformer_router_jitter
                if jitter > 0.0:
                    # Multiplicative input jitter is used by the original
                    # Switch router to encourage expert exploration.
                    if training:
                        noise = tf.random.uniform(
                            tf.shape(inputs),
                            minval=1.0 - jitter,
                            maxval=1.0 + jitter,
                            dtype=inputs.dtype
                        )
                        router_inputs = inputs * noise

            router_logits = self.router(router_inputs)
            router_probabilities = tf.nn.softmax(router_logits, axis=-1)
            expert_indices = tf.argmax(
                router_probabilities, axis=-1, output_type=tf.int32
            )
            assignments = tf.one_hot(
                expert_indices, depth=self.num_experts,
                dtype=router_probabilities.dtype
            )

            valid = tf.cast(valid_mask, router_probabilities.dtype)[..., None]
            assignments = assignments * valid
            routing_weights = router_probabilities * assignments

            # Every token is assigned to exactly one expert.  We evaluate the
            # small six-expert bank together and retain only the routed output;
            # this avoids token dropping and is stable on a single GPU.
            expert_outputs = tf.stack(
                [expert(inputs, training=training) for expert in self.experts],
                axis=2
            )
            output = tf.reduce_sum(
                expert_outputs * routing_weights[..., None], axis=2
            )

            valid_count = tf.maximum(tf.reduce_sum(valid), 1.0)
            importance = tf.reduce_sum(
                router_probabilities * valid, axis=[0, 1]
            ) / valid_count
            load = tf.reduce_sum(assignments, axis=[0, 1]) / valid_count
            balance_loss = (
                tf.cast(self.num_experts, router_probabilities.dtype)
                * tf.reduce_sum(importance * load)
            )
            self.add_loss(
                args.switch_transformer_router_aux_loss * balance_loss
            )
            if use_router_stabilization:
                # Router z-loss prevents extremely large gate logits while
                # leaving top-1 expert selection unchanged.
                log_z = tf.reduce_logsumexp(router_logits, axis=-1)
                valid_tokens = tf.cast(valid_mask, log_z.dtype)
                z_loss = tf.reduce_sum(
                    tf.square(log_z) * valid_tokens
                ) / tf.maximum(tf.reduce_sum(valid_tokens), 1.0)
                self.add_loss(
                    args.switch_transformer_router_z_loss * z_loss
                )
            return output * valid

    class SwitchTransformerBlock(tf.keras.layers.Layer):
        def __init__(self):
            super().__init__(name='switch_transformer_block')
            embedding_dim = args.switch_transformer_embedding_dim
            self.attention = tf.keras.layers.MultiHeadAttention(
                num_heads=args.switch_transformer_num_heads,
                key_dim=args.switch_transformer_key_dim
            )
            self.switch_ffn = TopOneSwitchFeedForward()
            self.norm_a = tf.keras.layers.LayerNormalization(epsilon=1e-6)
            self.norm_b = tf.keras.layers.LayerNormalization(epsilon=1e-6)
            self.dropout_a = tf.keras.layers.Dropout(
                args.switch_transformer_dropout
            )
            self.dropout_b = tf.keras.layers.Dropout(
                args.switch_transformer_dropout
            )
            self.embedding_dim = embedding_dim

        def call(self, inputs, valid_mask, training=None):
            pairwise_mask = tf.logical_and(
                valid_mask[:, :, None], valid_mask[:, None, :]
            )
            attention_output = self.attention(
                inputs, inputs, attention_mask=pairwise_mask,
                training=training
            )
            attention_output = self.dropout_a(
                attention_output, training=training
            )
            normalized = self.norm_a(inputs + attention_output)
            switch_output = self.switch_ffn(
                normalized, valid_mask, training=training
            )
            switch_output = self.dropout_b(switch_output, training=training)
            return self.norm_b(normalized + switch_output)

    tokens = tf.keras.layers.Input(
        shape=(max_length,), dtype='int32', name='activity_prefix'
    )
    valid_mask = tf.not_equal(tokens, 0)
    x = TokenAndPositionEmbedding()(tokens)
    x = SwitchTransformerBlock()(x, valid_mask)

    float_mask = tf.cast(valid_mask, x.dtype)[..., None]
    summed = tf.reduce_sum(x * float_mask, axis=1)
    denominator = tf.maximum(tf.reduce_sum(float_mask, axis=1), 1.0)
    average_pooled = summed / denominator
    if use_contextual_head:
        # Right padding makes sum(mask)-1 the final observed activity.  This
        # representation preserves the immediate process state while the
        # average branch captures the complete prefix context.
        last_indices = tf.maximum(
            tf.reduce_sum(tf.cast(valid_mask, tf.int32), axis=1) - 1,
            0
        )
        last_pooled = tf.gather(
            x, last_indices, axis=1, batch_dims=1
        )
        x = tf.keras.layers.Concatenate(
            name='last_and_average_pooling'
        )([last_pooled, average_pooled])
    else:
        x = average_pooled
    x = tf.keras.layers.Dropout(
        args.switch_transformer_dropout, name='classification_dropout'
    )(x)
    if use_contextual_head:
        x = tf.keras.layers.Dense(
            args.switch_transformer_classification_hidden_dim,
            activation='relu',
            name='classification_hidden'
        )(x)
        x = tf.keras.layers.Dropout(
            args.switch_transformer_dropout,
            name='classification_hidden_dropout'
        )(x)
    outputs = tf.keras.layers.Dense(
        num_activities, activation='linear', name='next_activity_logits'
    )(x)
    return tf.keras.Model(
        inputs=tokens, outputs=outputs, name='switch_transformer_ppm'
    )


def run_switch_transformer_fold(
    args, train_data_with_ids, test_data_with_ids, activity_to_id, df_log=None
):
    """Train and evaluate one case-level cross-validation fold."""
    del df_log
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError(
            'Switch-Transformer requires TensorFlow compatible with the '
            'active Python environment.'
        ) from exc

    if not train_data_with_ids:
        raise ValueError('Switch-Transformer received an empty training fold.')

    offline_started_at = time.perf_counter()
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.random_state)

    fitting_records, validation_records = _split_training_cases(
        train_data_with_ids,
        args.switch_transformer_validation_split,
        args.random_state
    )
    training_traces = [trace for _, trace in train_data_with_ids]
    fitting_traces = [trace for _, trace in fitting_records]
    validation_traces = [trace for _, trace in validation_records]
    test_traces = [trace for _, trace in test_data_with_ids]
    # The paper defines ml as the maximum complete trace length.
    max_length = max(len(trace) for trace in training_traces)

    PrefixSequence = _make_prefix_sequence_class(tf)

    def make_sequence(traces, shuffle):
        return PrefixSequence(
            traces,
            activity_to_id,
            max_length,
            args.switch_transformer_batch_size,
            shuffle=shuffle,
            random_state=args.random_state
        )

    train_sequence = make_sequence(fitting_traces, True)
    validation_data = None
    monitor = 'loss'
    if validation_traces:
        validation_data = make_sequence(validation_traces, False)
        monitor = 'val_loss'

    model = _build_switch_transformer(
        tf, args, max_length, len(activity_to_id)
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=args.switch_transformer_learning_rate
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy()]
    )
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor=monitor,
        patience=args.switch_transformer_patience,
        min_delta=args.switch_transformer_min_delta,
        mode='min',
        restore_best_weights=True,
        verbose=0
    )
    history = model.fit(
        train_sequence,
        validation_data=validation_data,
        epochs=args.switch_transformer_epochs,
        callbacks=[early_stopping],
        verbose=args.switch_transformer_verbose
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
        'continuous_features': '',
        'num_experts': args.switch_transformer_num_experts,
        'switch_profile': args.switch_transformer_profile,
        'router_jitter': (
            args.switch_transformer_router_jitter
            if args.switch_transformer_profile in {
                'stable_router', 'combined'
            }
            else 0.0
        ),
        'router_z_loss': (
            args.switch_transformer_router_z_loss
            if args.switch_transformer_profile in {
                'stable_router', 'combined'
            }
            else 0.0
        ),
        'pooling': (
            'last_and_masked_average'
            if args.switch_transformer_profile in {
                'contextual_head', 'combined'
            }
            else 'masked_average'
        ),
        'classification_hidden_dim': (
            args.switch_transformer_classification_hidden_dim
            if args.switch_transformer_profile in {
                'contextual_head', 'combined'
            }
            else 0
        )
    }

    del model, train_sequence, validation_data, test_sequence, logits
    tf.keras.backend.clear_session()
    gc.collect()
    return result
