from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


class ModelEvaluation:
    def evaluate(self, actual_answers, predicted_answers):
        print("Accuracy:", accuracy_score(actual_answers, predicted_answers))

        print("Confusion matrix (rows = actual, columns = guessed):")
        print(confusion_matrix(
            actual_answers,
            predicted_answers,
            labels=["ham", "spam"],
        ))

        print(classification_report(
            actual_answers,
            predicted_answers,
            labels=["ham", "spam"],
            zero_division=0,
        ))