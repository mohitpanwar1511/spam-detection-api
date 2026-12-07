import joblib

model = joblib.load("artifacts/spam_classifier.joblib")

message = input("Type a message to check: ")
prediction = model.predict([message])[0]

print(f"Prediction: {prediction}")

classes = list(model.classes_)
spam_index = classes.index("spam")
spam_probability = model.predict_proba([message])[0][spam_index]

print(f"Spam probability: {spam_probability:.1%}")