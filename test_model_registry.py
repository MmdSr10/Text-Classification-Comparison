
from src.models.registry import get_model


# Create model using registry
model = get_model("logistic_regression")

print("Model name:", model.name)
print("Model object:", model)


# Create model with custom parameters
custom_model = get_model(
    "logistic_regression",
    C=0.5,
    max_iter=2000
)

print("\nCustom model:")
print(custom_model.build())


# Test invalid model name
try:
    get_model("unknown_model")

except ValueError as error:
    print("\nError:", error)
