
import pandas as pd
from pathlib import Path


def compare_models():

    results = {
        "Logistic Regression": {
            "Accuracy": 0.9443,
            "Precision": 0.8019,
            "Recall": 0.7065,
            "F1-score": 0.7512,
            "ROC-AUC": 0.9596,
            "PR-AUC": 0.8394
        },

        "Naive Bayes": {
            "Accuracy": 0.9311,
            "Precision": 0.7516,
            "Recall": 0.6281,
            "F1-score": 0.6843,
            "ROC-AUC": 0.9164,
            "PR-AUC": 0.7580
        },

        "Linear SVM": {
            "Accuracy": 0.9425,
            "Precision": 0.8025,
            "Recall": 0.6854,
            "F1-score": 0.7393,
            "ROC-AUC": 0.9494,
            "PR-AUC": 0.8241
        },

        "LSTM": {
            "Accuracy": 0.9251,
            "Precision": 0.6440,
            "Recall": 0.8276,
            "F1-score": 0.7244,
            "ROC-AUC": 0.9458,
            "PR-AUC": 0.8191
        }
    }

    df = pd.DataFrame(results).T

    print("\nModel Comparison")
    print("=" * 90)
    print(df.to_string(float_format=lambda x: f"{x:.4f}"))

    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "model_comparison.csv"

    df.to_csv(output_path, index=True)

    print("\nResults saved to:", output_path)


if __name__ == "__main__":
    compare_models()
