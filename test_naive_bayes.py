from src.models.registry import get_model


model = get_model(
    "naive_bayes",
    alpha=1.0,
    fit_prior=True
)

print("Model name:", model.name)
print("Model object:", model)

print("\nCustom model:")
print(model.build())

print("\nAvailable models:")
from src.models.registry import MODELS
print(list(MODELS.keys()))