
import pandas as pd
import numpy as np


from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from src.features.dataset_features import extract_tfidf_features
from src.models.registry import get_model


def run_threshold_experiment():

    # 1. Extract features
    print("Extracting TF-IDF features...")

    features = extract_tfidf_features(
        dataset_name="wikiattack",
        max_features=20000,
        ngram_range=(1, 1)
    )

    X_train = features["X_train"]
    X_dev = features["X_dev"]

    y_train = features["y_train"]
    y_dev = features["y_dev"]

    # 2. Create and train model
    print("\nTraining Logistic Regression...")

    model = get_model(
        "logistic_regression",
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    model.fit(X_train, y_train)

    # 3. Get positive class probabilities
    print("\nCalculating probabilities...")

    y_proba = model.predict_proba(X_dev)[:, 1]

    # 4. Evaluate different thresholds
    thresholds = np.arange(0.60, 0.801, 0.01)

    results = []

    for threshold in thresholds:

        y_pred = (y_proba >= threshold).astype(int)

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

    # 5. Display results
    results_df = pd.DataFrame(results)

    print("\nThreshold Comparison")
    print("-" * 65)

    print(
        results_df.to_string(
            index=False,
            formatters={
                "threshold": "{:.2f}".format,
                "precision": "{:.4f}".format,
                "recall": "{:.4f}".format,
                "f1": "{:.4f}".format
            }
        )
    )

    # 6. Best threshold based on F1
    best_index = results_df["f1"].idxmax()
    best_result = results_df.loc[best_index]

    print("\nBest Threshold Based on F1:")
    print(best_result)

    # 7. Confusion matrix at best threshold
    best_threshold = best_result["threshold"]

    best_predictions = (
        y_proba >= best_threshold
    ).astype(int)

    print("\nConfusion Matrix at Best Threshold:")
    print(confusion_matrix(y_dev, best_predictions))


if __name__ == "__main__":
    run_threshold_experiment()
