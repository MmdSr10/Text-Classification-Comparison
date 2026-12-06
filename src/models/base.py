from abc import ABC, abstractmethod


class BaseModel(ABC):

    def __init__(self, name: str):
        self.name = name
        self.model = None

    @abstractmethod
    def build(self):
        pass

    def fit(self, X, y):

        if self.model is None:
            self.model = self.build()

        self.model.fit(X, y) #type:ignore

        return self

    def predict(self, X):

        if self.model is None:
            raise RuntimeError(
                f"{self.name} has not been trained yet."
            )

        return self.model.predict(X)

    def predict_proba(self, X):

        if self.model is None:
            raise RuntimeError(
                f"{self.name} has not been trained yet."
            )

        if not hasattr(self.model, "predict_proba"):
            raise NotImplementedError(
                f"{self.name} does not support predict_proba."
            )

        return self.model.predict_proba(X)

    def decision_function(self, X):

        if self.model is None:
            raise RuntimeError(
                f"{self.name} has not been trained yet."
            )

        if not hasattr(self.model, "decision_function"):
            raise NotImplementedError(
                f"{self.name} does not support decision_function."
            )

        return self.model.decision_function(X)