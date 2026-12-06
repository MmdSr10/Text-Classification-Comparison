from sklearn.naive_bayes import MultinomialNB
from src.models.base import BaseModel


class NaiveBayesModel(BaseModel):
    def __init__(
        self,
        alpha=1.0,
        fit_prior=True
    ):
        super().__init__(name="Multinomial Naive Bayes")

        self.alpha = alpha
        self.fit_prior = fit_prior

    def build(self): #type:ignore
        return MultinomialNB(
            alpha=self.alpha,
            fit_prior=self.fit_prior
        )