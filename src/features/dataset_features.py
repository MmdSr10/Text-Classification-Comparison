
from src.data.registry import get_dataset
from src.features.tfidf import TfidfFeatureExtractor


def split_dataset(data):

    train_data = data[data["split"] == "train"]
    dev_data = data[data["split"] == "dev"]
    test_data = data[data["split"] == "test"]

    return train_data, dev_data, test_data


def extract_tfidf_features(
    dataset_name: str,
    max_features=None,
    ngram_range=(1, 1)
):

    # 1. Load dataset
    dataset = get_dataset(dataset_name)
    data = dataset.load()

    # 2. Split dataset
    train_data, dev_data, test_data = split_dataset(data)

    # 3. Separate text and labels
    X_train_text = train_data["text"]
    X_dev_text = dev_data["text"]
    X_test_text = test_data["text"]

    y_train = train_data["label"]
    y_dev = dev_data["label"]
    y_test = test_data["label"]

    # 4. Initialize TF-IDF
    extractor = TfidfFeatureExtractor(
        max_features=max_features,
        ngram_range=ngram_range
    )

    # 5. Fit only on training data
    X_train = extractor.fit_transform(X_train_text)

    # 6. Transform dev and test
    X_dev = extractor.transform(X_dev_text)
    X_test = extractor.transform(X_test_text)

    return {
        "X_train": X_train,
        "X_dev": X_dev,
        "X_test": X_test,
        "y_train": y_train,
        "y_dev": y_dev,
        "y_test": y_test,
        "extractor": extractor
    }
