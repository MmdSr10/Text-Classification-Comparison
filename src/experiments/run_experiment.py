
from src.features.dataset_features import extract_tfidf_features
from src.models.registry import get_model
from src.evaluation.metrics import print_evaluation


def run_experiment():

    # 1. Extract TF-IDF features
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

    # 2. Create model
    print("\nCreating Logistic Regression model...")

    model = get_model(
        "logistic_regression",
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    # 3. Train model
    print("\nTraining model...")

    model.fit(X_train, y_train)

    print("Training completed.")

    # 4. Predict on validation data
    print("\nPredicting on validation data...")

    y_pred = model.predict(X_dev)

    y_proba = model.predict_proba(X_dev)[:, 1]

    # 5. Evaluation
    print_evaluation(
        y_true=y_dev,
        y_pred=y_pred,
        y_proba=y_proba
    )


if __name__ == "__main__":
    run_experiment()
