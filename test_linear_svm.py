from src.models.registry import get_model


model = get_model(
    "linear_svm",
    C=1.0,
    class_weight="balanced",
    max_iter=2000,
    random_state=42
)

print("Model name:", model.name)
print("Model object:", model)

print("\nCustom model:")
print(model.build())

print("\nAvailable models:")

from src.models.registry import MODELS
print(list(MODELS.keys()))