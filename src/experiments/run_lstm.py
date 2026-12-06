from src.features.dataset_sequences import extract_sequence_features
from src.models.lstm import LSTMModel


def run_experiment():

    print("Loading dataset and preparing sequences...")

    features = extract_sequence_features(
        dataset_name="wikiattack",
        num_words=20000,
        max_length=150
    )

    X_train = features["X_train"]
    X_dev = features["X_dev"]

    y_train = features["y_train"]
    y_dev = features["y_dev"]

    print("\nCreating LSTM model...")

    model = LSTMModel(
        vocab_size=features["vocab_size"],
        max_length=150,
        embedding_dim=128,
        lstm_units=64,
        dropout=0.3,
        learning_rate=0.001
    )

    print("\nTraining model...")

    model.fit(
        X=X_train,
        y=y_train,
        validation_data=(X_dev, y_dev),
        epochs=5,
        batch_size=64
    )

    print("\nTraining completed.")

    print("\nEvaluating model on Dev...")

    results = model.model.evaluate(
        X_dev,
        y_dev,
        batch_size=64,
        return_dict=True
    )

    for metric, value in results.items():
        print(f"{metric}: {value:.4f}")


if __name__ == "__main__":
    run_experiment()