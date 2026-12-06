import tensorflow as tf


class LSTMModel:

    def __init__(
        self,
        vocab_size,
        max_length=150,
        embedding_dim=128,
        lstm_units=64,
        dropout=0.3,
        learning_rate=0.001
    ):
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.embedding_dim = embedding_dim
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.learning_rate = learning_rate

        self.model = self.build()

    def build(self):

        model = tf.keras.Sequential([
            tf.keras.layers.Input(
                shape=(self.max_length,)
            ),

            tf.keras.layers.Embedding(
                input_dim=self.vocab_size,
                output_dim=self.embedding_dim,
                mask_zero=True
            ),

            tf.keras.layers.LSTM(
                self.lstm_units
            ),

            tf.keras.layers.Dropout(
                self.dropout
            ),

            tf.keras.layers.Dense(
                32,
                activation="relu"
            ),

            tf.keras.layers.Dropout(
                0.2
            ),

            tf.keras.layers.Dense(
                1,
                activation="sigmoid"
            )
        ])

        model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self.learning_rate
            ),
            loss="binary_crossentropy",
            metrics=[
                "accuracy",
                tf.keras.metrics.AUC(name="roc_auc"),
                tf.keras.metrics.AUC(
                    curve="PR",
                    name="pr_auc"
                )
            ]
        )

        return model

    def fit(
        self,
        X,
        y,
        validation_data=None,
        epochs=5,
        batch_size=64
    ):

        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=2,
                restore_best_weights=True
            )
        ]

        class_weight = {
            0: 0.566,
            1: 4.303
        }

        self.history = self.model.fit(
            X,
            y,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            class_weight=class_weight,
            callbacks=callbacks
        )

        return self

    def predict_proba(self, X):
        return self.model.predict(
            X,
            batch_size=64,
            verbose=0
        ).ravel()

    def predict(self, X, threshold=0.5):
        probabilities = self.predict_proba(X)
        return (probabilities >= threshold).astype(int)