
from src.features.dataset_features import extract_tfidf_features
from src.models.registry import get_model
from src.evaluation.metrics import print_evaluation


def run_final_test():

    # 1. Extract features
    print("Extracting TF-IDF features...")

    features = extract_tfidf_features(
        dataset_name="wikiattack",
        max_features=20000,
        ngram_range=(1, 1)
    )

    X_train = features["X_train"]
    X_test = features["X_test"]

    y_train = features["y_train"]
    y_test = features["y_test"]

    # 2. Create model with selected parameters
    model = get_model(
        "logistic_regression",
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    # 3. Train only on training data
    print("\nTraining final evaluation model...")
    model.fit(X_train, y_train)

    # 4. Predict probabilities on test data
    print("\nPredicting on test data...")
    y_proba = model.predict_proba(X_test)[:, 1]

    # 5. Evaluate default threshold
    print("\n========== THRESHOLD 0.50 ==========")

    y_pred_default = (y_proba >= 0.50).astype(int)

    print_evaluation(
        y_true=y_test,
        y_pred=y_pred_default,
        y_proba=y_proba
    )

    # 6. Evaluate selected threshold
    print("\n========== THRESHOLD 0.71 ==========")

    y_pred_selected = (y_proba >= 0.71).astype(int)

    print_evaluation(
        y_true=y_test,
        y_pred=y_pred_selected,
        y_proba=y_proba
    )


if __name__ == "__main__":
    run_final_test()
