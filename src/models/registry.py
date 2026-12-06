from src.models.logistic_regression import LogisticRegressionModel
from src.models.naive_bayes import NaiveBayesModel
from src.models.linear_svm import LinearSVMModel


MODELS = {
    "logistic_regression": LogisticRegressionModel,
    "naive_bayes": NaiveBayesModel,
    "linear_svm": LinearSVMModel,
}


def get_model(name: str, **kwargs):

    name = name.lower().strip()

    if name not in MODELS:
        available = list(MODELS.keys())

        raise ValueError(
            f"Unknown model: {name}. "
            f"Available models: {available}"
        )

    model_class = MODELS[name]

    return model_class(**kwargs)