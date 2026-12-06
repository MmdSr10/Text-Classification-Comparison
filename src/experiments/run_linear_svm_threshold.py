import numpy as np

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

from src.features.dataset_features import extract_tfidf_features
from src.models.registry import get_model


def run_threshold_experiment():

    print("Loading dataset and extracting TF-IDF features...")

    features = extract_tfidf_features(
        dataset_name="wikiattack",
        max_features=20000,
        ngram_range=(1, 1)
    )

    X_train = features["X_train"]
    X_dev = features["X_dev"]

    y_train = features["y_train"]
    y_dev = features["y_dev"]

    print("\nCreating Linear SVM model...")

    model = get_model(
        "linear_svm",
        C=1.0,
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    )

    print("\nTraining model...")

    model.fit(X_train, y_train)

    print("Training completed.")

    print("\nCalculating decision scores...")

    y_scores = model.decision_function(X_dev)

    thresholds = np.arange(-0.5, 0.51, 0.1)

    results = []

    print("\nThreshold Evaluation")
    print("-" * 60)

    print(
        f"{'Threshold':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
    )

    for threshold in thresholds:

        y_pred = (y_scores >= threshold).astype(int)

        precision = precision_score(
            y_dev, y_pred, zero_division=0
        )

        recall = recall_score(
            y_dev, y_pred, zero_division=0
        )

        f1 = f1_score(
            y_dev, y_pred, zero_division=0
        )

        results.append({
            "threshold": threshold,
            "precision": precision,
            "recall": recall,
            "f1": f1
        })

        print(
            f"{threshold:<12.2f}"
            f"{precision:<12.4f}"
            f"{recall:<12.4f}"
            f"{f1:<12.4f}"
        )

    best_result = max(results, key=lambda x: x["f1"])

    print("\nBest Threshold")
    print("-" * 40)

    for name, value in best_result.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    run_threshold_experiment()