from src.features.dataset_sequences import extract_sequence_features
from src.models.lstm import LSTMModel


def main():

    features = extract_sequence_features(
        dataset_name="wikiattack",
        num_words=20000,
        max_length=150
    )

    model = LSTMModel(
        vocab_size=features["vocab_size"],
        max_length=150
    )

    model.model.summary()


if __name__ == "__main__":
    main()