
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


def calculate_metrics(y_true, y_pred, y_proba=None):

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),

        "f1": f1_score(
            y_true, y_pred, zero_division=0
        ),
    }

    if y_proba is not None:
        metrics["roc_auc"] = roc_auc_score(
            y_true, y_proba
        )

        metrics["pr_auc"] = average_precision_score(
            y_true, y_proba
        )

    return metrics


def print_evaluation(y_true, y_pred, y_proba=None):

    metrics = calculate_metrics(
        y_true, y_pred, y_proba
    )

    print("\nEvaluation Metrics")
    print("-" * 40)

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, y_pred))

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            zero_division=0
        )
    )
