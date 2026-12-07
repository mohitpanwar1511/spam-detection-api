import re

from sklearn.feature_extraction.text import CountVectorizer
from scipy.sparse import csr_matrix, hstack


class DataTransformation:
    def clean_message(self, message):
        from nltk.corpus import stopwords
        from nltk.stem.porter import PorterStemmer

        message = re.sub(r"[^a-zA-Z]", " ", str(message))
        message = message.lower()
        words = message.split()

        stop_words = set(stopwords.words("english"))
        stemmer = PorterStemmer()
        cleaned_words = []

        for word in words:
            if word not in stop_words:
                cleaned_words.append(stemmer.stem(word))

        return " ".join(cleaned_words)

    def _extra_features(self, messages):
        values = []

        for message in messages:
            message = str(message)
    
            values.append([len(message) / 1000, message.count("!") / 10])
        return csr_matrix(values)

    def __init__(self):
        self.vectorizer = CountVectorizer()

    def fit_vectorizer(self, messages):
        messages = list(messages)
        cleaned_messages = [
            self.clean_message(message) for message in messages
        ]

        word_counts = self.vectorizer.fit_transform(cleaned_messages)
        extra_features = self._extra_features(messages)

        return hstack([word_counts, extra_features], format="csr")

    def transform_with_vectorizer(self, messages):
        messages = list(messages)
        cleaned_messages = [
            self.clean_message(message) for message in messages
        ]

        word_counts = self.vectorizer.transform(cleaned_messages)
        extra_features = self._extra_features(messages)

        return hstack([word_counts, extra_features], format="csr")