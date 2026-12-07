from sklearn.naive_bayes import MultinomialNB


class ModelTrainer:
    def train_model(self, X_train, y_train):
        model = MultinomialNB()
        model.fit(X_train, y_train)
        return model