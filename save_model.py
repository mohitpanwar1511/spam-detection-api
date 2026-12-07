from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.components.message_feature_transformer import MessageFeatureTransformer


data = pd.read_csv("spamham.csv")

model = Pipeline(
    [
        ("features", MessageFeatureTransformer()),
        ("classifier", LogisticRegression(C=10, max_iter=5000)),
    ]
)

# Train the final model using all available messages.
model.fit(data["Message"], data["Label"])

output_path = Path("artifacts") / "spam_classifier.joblib"
output_path.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, output_path)
print(f"Saved trained model to: {output_path}")