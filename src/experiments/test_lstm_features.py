from src.features.dataset_sequences import extract_sequence_features


def main():
    print("Loading dataset and preparing sequences...")

    features = extract_sequence_features(
        dataset_name="wikiattack",
        num_words=20000,
        max_length=150
    )

    X_train = features["X_train"]
    X_dev = features["X_dev"]
    X_test = features["X_test"]

    print("\nDATA SHAPES")
    print("-" * 40)

    print("Train:", X_train.shape)
    print("Dev:", X_dev.shape)
    print("Test:", X_test.shape)

    print("\nVOCABULARY")
    print("-" * 40)

    print("Vocabulary size:", features["vocab_size"])

    print("\nSAMPLE SEQUENCE")
    print("-" * 40)

    print(X_train[0])

    print("\nLABEL DISTRIBUTION")
    print("-" * 40)

    for name in ["y_train", "y_dev", "y_test"]:
        labels = features[name]
        print(f"{name}:")
        print(f"  Class 0: {(labels == 0).sum()}")
        print(f"  Class 1: {(labels == 1).sum()}")


if __name__ == "__main__":
    main()