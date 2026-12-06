
from src.data.wikiattack import WikiAttackDataset


# Available datasets
DATASETS = {
    "wikiattack": WikiAttackDataset,
}


def get_dataset(name: str):

    name = name.lower().strip()

    if name not in DATASETS:
        available = list(DATASETS.keys())

        raise ValueError(
            f"Unknown dataset: {name}. "
            f"Available datasets: {available}"
        )

    dataset_class = DATASETS[name]

    return dataset_class()
