from sklearn.base import BaseEstimator, TransformerMixin

from src.components.data_transformation import DataTransformation


class MessageFeatureTransformer(BaseEstimator, TransformerMixin):
    def fit(self, messages, labels=None):
        self.transformation = DataTransformation()
        self.transformation.fit_vectorizer(messages)
        return self

    def transform(self, messages):
        return self.transformation.transform_with_vectorizer(messages)