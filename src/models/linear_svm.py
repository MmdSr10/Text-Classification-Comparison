from sklearn.svm import LinearSVC
from src.models.base import BaseModel


class LinearSVMModel(BaseModel):

    def __init__(
        self,
        C=1.0,
        class_weight="balanced",
        max_iter=2000,
        random_state=42
    ):
        super().__init__(name="Linear SVM")

        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.random_state = random_state

    def build(self):#type:ignore
        return LinearSVC(
            C=self.C,
            class_weight=self.class_weight,
            max_iter=self.max_iter,
            random_state=self.random_state
        )