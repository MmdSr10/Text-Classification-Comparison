
from pathlib import Path

import pandas as pd

from src.data.base import BaseDataset


class WikiAttackDataset(BaseDataset):

    def __init__(self):
        super().__init__(name="WikiAttack")

        self.base_dir = Path(__file__).resolve().parents[2]
        self.raw_dir = self.base_dir / "data" / "raw"

        self.comments_path = (
            self.raw_dir / "attack_annotated_comments.tsv"
        )

        self.annotations_path = (
            self.raw_dir / "attack_annotations.tsv"
        )

    def load(self) -> pd.DataFrame:

        # 1. Load comments
        comments = pd.read_csv(
            self.comments_path,
            sep="\t",
            index_col=0
        )

        # 2. Load annotations
        annotations = pd.read_csv(
            self.annotations_path,
            sep="\t"
        )

        # 3. Aggregate annotations
        labels = annotations.groupby("rev_id")["attack"].agg(
            mean_attack="mean",
            annotation_count="count"
        )

        # 4. Majority voting
        labels["label"] = (
            labels["mean_attack"] > 0.5
        ).astype("int8")

        # 5. Detect ties
        labels["is_tie"] = (
            labels["mean_attack"] == 0.5
        )

        # 6. Merge comments and labels
        comments = comments.reset_index()

        data = comments.merge(
            labels.reset_index(),
            on="rev_id",
            how="left",
            validate="one_to_one"
        )

        # 7. Validate merge
        if data["label"].isnull().any():
            raise ValueError(
                "Some WikiAttack comments have no annotations."
            )

        # 8. Standardize dataset
        standardized_data = self.standardize(
            data=data,
            text_column="comment",
            label_column="label",
            split_column="split"
        )

        return standardized_data


if __name__ == "__main__":

    dataset = WikiAttackDataset()

    data = dataset.load()

    print("\n========== STANDARDIZED WIKIATTACK ==========")

    print("Shape:", data.shape)
    print("Columns:", data.columns.tolist())

    print("\nLabel distribution:")
    print(data["label"].value_counts())

    print("\nSplit distribution:")
    print(data["split"].value_counts())

    print("\nDataset preview:")
    print(data.head())
