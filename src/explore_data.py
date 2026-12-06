from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "raw"


def explore_data():

    comments_path = DATA_DIR / "attack_annotated_comments.tsv"
    annotations_path = DATA_DIR / "attack_annotations.tsv"

    comments = pd.read_csv(
        comments_path,
        sep="\t",
        index_col=0
    )

    annotations = pd.read_csv(
        annotations_path,
        sep="\t"
    )

    print("\n========== COMMENTS ==========")
    print("Shape:", comments.shape)
    print("Columns:", comments.columns.tolist())
    print("\nFirst 5 rows:")
    print(comments.head())

    print("\nMissing values:")
    print(comments.isnull().sum())

    if "split" in comments.columns:
        print("\nData splits:")
        print(comments["split"].value_counts())

    print("\n========== ANNOTATIONS ==========")
    print("Shape:", annotations.shape)
    print("Columns:", annotations.columns.tolist())
    print("\nFirst 5 rows:")
    print(annotations.head())

    print("\nUnique comments:", annotations["rev_id"].nunique())
    print("Unique annotators:", annotations["worker_id"].nunique())

    print("\nAnnotations per comment:")
    print(annotations.groupby("rev_id").size().describe())


if __name__ == "__main__":
    explore_data()