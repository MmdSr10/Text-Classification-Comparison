from abc import ABC, abstractmethod

import pandas as pd


class BaseDataset(ABC):

    def __init__(self, name: str):
        self.name = name

    @abstractmethod
    def load(self) -> pd.DataFrame:
        """
        Load the dataset and return a DataFrame.
        """
        pass

    def standardize(
        self,
        data: pd.DataFrame,
        text_column: str,
        label_column: str,
        split_column: str = "split"
    ) -> pd.DataFrame:
        """
        Convert dataset columns to the project's standard format.
        """

        required_columns = [text_column, label_column]

        if split_column in data.columns:
            required_columns.append(split_column)

        # Check required columns
        missing_columns = [
            column for column in required_columns
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in {self.name}: {missing_columns}"
            )

        # Select relevant columns
        if split_column in data.columns:
            result = data[
                [text_column, label_column, split_column]
            ].copy()
        else:
            result = data[
                [text_column, label_column]
            ].copy()

            result["split"] = "unsplit"

        # Rename columns
        result = result.rename(
            columns={
                text_column: "text",
                label_column: "label"
            }
        )

        # Validate missing values
        if result[["text", "label", "split"]].isnull().any().any():
            raise ValueError(
                f"Missing values detected in {self.name}"
            )

        # Standardize data types
        result["text"] = result["text"].astype("string")
        result["split"] = result["split"].astype("string")

        # Add dataset name
        result["dataset"] = self.name

        # Standard column order
        result = result[
            ["text", "label", "split", "dataset"]
        ]

        return result.reset_index(drop=True)