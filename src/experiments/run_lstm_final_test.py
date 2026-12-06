import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from src.features.dataset_sequences import extract_sequence_features
from src.models.lstm import LSTMModel


def run_final_test():

    print("Loading dataset and preparing sequences...")

    features = extract_sequence_features(
        dataset_name="wikiattack",
        num_words=20000,
        max_length=150
    )

    X_train = features["X_train"]
    X_dev = features["X_dev"]
    X_test = features["X_test"]

    y_train = features["y_train"]
    y_dev = features["y_dev"]
    y_test = features["y_test"]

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

    print("\nPredicting on Test data...")

    y_proba = model.predict_proba(X_test)
    y_pred = (y_proba >= 0.5).astype(int)

    print("\nFinal Test Evaluation")
    print("-" * 45)

    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"Recall:    {recall_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"F1-score:  {f1_score(y_test, y_pred, zero_division=0):.4f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_proba):.4f}")
    print(f"PR-AUC:    {average_precision_score(y_test, y_proba):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        zero_division=0
    ))


if __name__ == "__main__":
    run_final_test()
