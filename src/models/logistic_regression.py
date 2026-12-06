
from sklearn.linear_model import LogisticRegression

from src.models.base import BaseModel


class LogisticRegressionModel(BaseModel):

    def __init__(
        self,
        C=1.0,
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    ):

        super().__init__(name="Logistic Regression")

        self.C = C
        self.max_iter = max_iter
        self.class_weight = class_weight
        self.random_state = random_state

    def build(self): #type:ignore

        return LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            class_weight=self.class_weight,
            random_state=self.random_state,
            solver="liblinear"
        )
