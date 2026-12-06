from src.models.logistic_regression import LogisticRegressionModel


model = LogisticRegressionModel()

print("Model name:", model.name)

print("\nBefore training:")
print("Underlying model:", model.model)

# Build model
sklearn_model = model.build()

print("\nBuilt model:")
print(sklearn_model)

print("\nModel parameters:")
print(sklearn_model.get_params())
