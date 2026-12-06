from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfFeatureExtractor:

    def __init__(
        self,
        max_features=None,
        ngram_range=(1, 1),
        min_df=1,
        max_df=1.0,
        sublinear_tf=False
    ):

        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
            sublinear_tf=sublinear_tf
        )

        self.is_fitted = False

    def fit(self, texts):

        self.vectorizer.fit(texts)

        self.is_fitted = True

        return self

    def transform(self, texts):

        if not self.is_fitted:
            raise RuntimeError(
                "TF-IDF extractor must be fitted before transform."
            )

        return self.vectorizer.transform(texts)

    def fit_transform(self, texts):

        self.fit(texts)

        return self.transform(texts)

    def get_feature_names(self):

        if not self.is_fitted:
            raise RuntimeError(
                "TF-IDF extractor must be fitted first."
            )

        return self.vectorizer.get_feature_names_out()

    def get_vocabulary_size(self):

        if not self.is_fitted:
            raise RuntimeError(
                "TF-IDF extractor must be fitted first."
            )

        return len(self.vectorizer.vocabulary_)
