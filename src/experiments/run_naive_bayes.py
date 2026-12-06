from src.features.dataset_features import extract_tfidf_features
from src.models.registry import get_model
from src.evaluation.metrics import print_evaluation


def run_experiment():

    print("Loading dataset and extracting TF-IDF features...")

    features = extract_tfidf_features(
        dataset_name="wikiattack",
        max_features=20000,
        ngram_range=(1, 1)
    )

    X_train = features["X_train"]
    X_dev = features["X_dev"]

    y_train = features["y_train"]
    y_dev = features["y_dev"]

    print("\nCreating Multinomial Naive Bayes model...")

    model = get_model(
        "naive_bayes",
        alpha=1.0,
        fit_prior=True
    )

    print("\nModel configuration:")
    print(model.build())

    print("\nTraining model...")

    model.fit(X_train, y_train)

    print("Training completed.")

    print("\nPredicting on validation data...")

    y_pred = model.predict(X_dev)

    y_proba = model.predict_proba(X_dev)[:, 1]

    print_evaluation(
        y_true=y_dev,
        y_pred=y_pred,
        y_proba=y_proba
    )


if __name__ == "__main__":
    run_experiment()