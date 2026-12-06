from src.data.registry import get_dataset
from src.features.text_tokenizer import TextTokenizer


def extract_sequence_features(
    dataset_name,
    num_words=20000,
    max_length=150
):
    # Load dataset
    dataset = get_dataset(dataset_name)
    data = dataset.load()

    # Split dataset
    train_data = data[data["split"] == "train"]
    dev_data = data[data["split"] == "dev"]
    test_data = data[data["split"] == "test"]

    # Extract texts
    X_train_text = train_data["text"]
    X_dev_text = dev_data["text"]
    X_test_text = test_data["text"]

    # Extract labels
    y_train = train_data["label"].to_numpy()
    y_dev = dev_data["label"].to_numpy()
    y_test = test_data["label"].to_numpy()

    # Create tokenizer
    tokenizer = TextTokenizer(
        num_words=num_words,
        max_length=max_length
    )

    # Fit only on training data
    X_train = tokenizer.fit_transform(X_train_text)

    # Transform validation and test data
    X_dev = tokenizer.transform(X_dev_text)
    X_test = tokenizer.transform(X_test_text)

    return {
        "X_train": X_train,
        "X_dev": X_dev,
        "X_test": X_test,
        "y_train": y_train,
        "y_dev": y_dev,
        "y_test": y_test,
        "tokenizer": tokenizer,
        "vocab_size": tokenizer.get_vocabulary_size()
    }