from src.features.dataset_features import extract_tfidf_features
from src.models.registry import get_model
from src.evaluation.metrics import print_evaluation


def run_final_test():

    threshold = 0.40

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

    print("\nCreating Linear SVM model...")

    model = get_model(
        "linear_svm",
        C=1.0,
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    )

    print("\nTraining model...")

    model.fit(X_train, y_train)

    print("Training completed.")

    print("\nPredicting on test data...")

    y_scores = model.decision_function(X_test)

    y_pred = (y_scores >= threshold).astype(int)

    print(f"\nSelected Threshold: {threshold}")

    print_evaluation(
        y_true=y_test,
        y_pred=y_pred,
        y_proba=y_scores
    )


if __name__ == "__main__":
    run_final_test()