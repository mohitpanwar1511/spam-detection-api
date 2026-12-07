import pandas as pd

from src.components.message_feature_transformer import MessageFeatureTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


data = pd.read_csv("spamham.csv")

X = data["Message"]
y = data["Label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

models = {
    "Multinomial Naive Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(max_iter=5000),
    "Linear SVM": LinearSVC(max_iter=12000),
}

cross_validation = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

spam_f1 = make_scorer(f1_score, pos_label="spam")

scoring = {
    "accuracy": "accuracy",
    "spam_f1": spam_f1,
}

results = {}

for name, classifier in models.items():
    pipeline = Pipeline(
        [
            ("features", MessageFeatureTransformer()),
            ("classifier", classifier),
        ]
    )

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cross_validation,
        scoring=scoring,
    )

    results[name] = scores["test_spam_f1"].mean()

    print(f"\n{name}")
    print(
        "  Average cross-validation accuracy: "
        f"{scores['test_accuracy'].mean():.3f}"
    )
    print(
        "  Average cross-validation spam F1: "
        f"{scores['test_spam_f1'].mean():.3f}"
    )

print("\nTuning Logistic Regression...")

logistic_pipeline = Pipeline(
    [
        ("features", MessageFeatureTransformer()),
        ("classifier", LogisticRegression(max_iter=5000)),
    ]
)

parameter_grid = {
    "classifier__C": [0.01, 0.1, 1, 10],
}

grid_search = GridSearchCV(
    estimator=logistic_pipeline,
    param_grid=parameter_grid,
    scoring=spam_f1,
    cv=cross_validation,
    refit=True,
    verbose=2,
)

grid_search.fit(X_train, y_train)

print("\nBest Logistic Regression settings:")
print(grid_search.best_params_)
print(f"Best cross-validation spam F1: {grid_search.best_score_:.3f}")

best_pipeline = grid_search.best_estimator_
predictions = best_pipeline.predict(X_test)

print("\nFinal results on the held-out test set")
print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
print("Confusion matrix (rows = actual, columns = predicted; ham, then spam):")
print(confusion_matrix(y_test, predictions, labels=["ham", "spam"]))
print(classification_report(y_test, predictions))