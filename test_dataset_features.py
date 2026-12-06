from src.features.dataset_features import extract_tfidf_features
import numpy as np

features = extract_tfidf_features(
    dataset_name="wikiattack",
    max_features=20000,
    ngram_range=(1, 2)
)

for split in ["train", "dev", "test"]:

    X = features[f"X_{split}"]
    y = features[f"y_{split}"]

    print(f"\n========== {split.upper()} ==========")
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Matrix type:", type(X))
    print("Non-zero values:", X.nnz)


print("\nVocabulary size:")
print(features["extractor"].get_vocabulary_size())



print("\n========== DATA VALIDATION ==========")

for split in ["train", "dev", "test"]:

    X = features[f"X_{split}"]
    y = features[f"y_{split}"]

    print(f"\n{split.upper()}")

    # Check dimensions
    print("Samples match:", X.shape[0] == len(y))

    # Check labels
    print("Label distribution:")
    print(y.value_counts().sort_index())

    # Check invalid values
    print("Contains NaN:", np.isnan(X.data).any())

    print("Contains Inf:", np.isinf(X.data).any())
