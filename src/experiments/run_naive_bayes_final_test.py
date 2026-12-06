from src.features.dataset_features import extract_tfidf_features
from src.models.registry import get_model
from src.evaluation.metrics import print_evaluation


def run_final_test():

    threshold = 0.20

    print("Loading dataset and extracting TF-IDF features...")

    features = extract_tfidf_features(
        dataset_name="wikiattack",
        max_features=20000,
        ngram_range=(1, 1)
    )

    X_train = features["X_train"]
    X_test = features["X_test"]

    y_train = features["y_train"]
    y_test = features["y_test"]

    print("\nCreating Naive Bayes model...")

    model = get_model(
        "naive_bayes",
        alpha=1.0,
        fit_prior=True
    )

    print("\nTraining model...")

    model.fit(X_train, y_train)

    print("Training completed.")

    print("\nPredicting on test data...")

    y_proba = model.predict_proba(X_test)[:, 1]

    y_pred = (y_proba >= threshold).astype(int)

    print(f"\nSelected Threshold: {threshold}")

    print_evaluation(
        y_true=y_test,
        y_pred=y_pred,
        y_proba=y_proba
    )


if __name__ == "__main__":
    run_final_test()