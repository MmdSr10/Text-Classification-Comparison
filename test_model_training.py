
import numpy as np

from src.models.logistic_regression import LogisticRegressionModel


# Small sample dataset
X_train = np.array([
    [1, 0, 0],
    [2, 0, 0],
    [0, 1, 0],
    [0, 2, 0],
    [0, 0, 1],
    [0, 0, 2],
])

y_train = np.array([0, 0, 1, 1, 0, 0])


# Create model
model = LogisticRegressionModel()

print("Before training:")
print("Underlying model:", model.model)


# Train model
model.fit(X_train, y_train)

print("\nAfter training:")
print("Underlying model:", model.model)


# Predictions
predictions = model.predict(X_train)
probabilities = model.predict_proba(X_train)

print("\nPredictions:")
print(predictions)

print("\nProbabilities:")
print(probabilities)

print("\nProbability shape:", probabilities.shape)
