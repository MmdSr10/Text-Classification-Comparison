import tensorflow as tf


class TextTokenizer:
    def __init__(
        self,
        num_words=20000,
        max_length=150
    ):
        self.num_words = num_words
        self.max_length = max_length

        self.vectorizer = tf.keras.layers.TextVectorization(
            max_tokens=num_words,
            output_mode="int",
            output_sequence_length=max_length,
            standardize="lower_and_strip_punctuation"
        )

        self.is_fitted = False

    def fit(self, texts):
        text_dataset = tf.data.Dataset.from_tensor_slices(
            texts.astype(str).to_numpy()
        )

        self.vectorizer.adapt(text_dataset)

        self.is_fitted = True
        return self

    def transform(self, texts):
        if not self.is_fitted:
            raise RuntimeError(
                "Tokenizer must be fitted before transform."
            )

        texts = texts.astype(str).to_numpy()

        return self.vectorizer(texts).numpy()

    def fit_transform(self, texts):
        self.fit(texts)
        return self.transform(texts)

    def get_vocabulary_size(self):
        if not self.is_fitted:
            raise RuntimeError("Tokenizer must be fitted first.")

        return len(self.vectorizer.get_vocabulary())