
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


def plot_results():

    results_path = Path("results/model_comparison.csv")

    if not results_path.exists():
        raise FileNotFoundError(
            f"Results file not found: {results_path}"
        )

    df = pd.read_csv(results_path, index_col=0)

    output_dir = Path("results/plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. F1-score comparison
    plt.figure(figsize=(9, 5))

    df["F1-score"].plot(
        kind="bar",
        title="F1-score Comparison"
    )

    plt.ylabel("F1-score")
    plt.xlabel("Model")
    plt.ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(output_dir / "f1_comparison.png", dpi=300)
    plt.close()

    # 2. Precision and Recall comparison
    plt.figure(figsize=(9, 5))

    df[["Precision", "Recall"]].plot(
        kind="bar",
        figsize=(9, 5)
    )

    plt.title("Precision and Recall Comparison")
    plt.ylabel("Score")
    plt.xlabel("Model")
    plt.ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(
        output_dir / "precision_recall_comparison.png",
        dpi=300
    )
    plt.close()

    # 3. ROC-AUC and PR-AUC comparison
    plt.figure(figsize=(9, 5))

    df[["ROC-AUC", "PR-AUC"]].plot(
        kind="bar",
        figsize=(9, 5)
    )

    plt.title("ROC-AUC and PR-AUC Comparison")
    plt.ylabel("Score")
    plt.xlabel("Model")
    plt.ylim(0, 1)
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    plt.savefig(
        output_dir / "auc_comparison.png",
        dpi=300
    )
    plt.close()

    print("All plots generated successfully.")

    print("\nSaved files:")

    for file in output_dir.glob("*.png"):
        print(file)


if __name__ == "__main__":
    plot_results()
