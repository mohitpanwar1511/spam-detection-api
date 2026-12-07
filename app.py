import os
from datetime import datetime, timezone

import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from pymongo import MongoClient

model = joblib.load("artifacts/spam_classifier.joblib")

# "mongo" will be the MongoDB service name in Docker Compose.
mongo_client = MongoClient(
    os.getenv("MONGODB_URI", "mongodb://mongo:27017")
)
predictions = mongo_client["spam_detection"]["predictions"]

app = FastAPI(title="Spam Detection API")


class MessageRequest(BaseModel):
    message: str


@app.post("/predict")
def predict_message(request: MessageRequest):
    prediction = str(model.predict([request.message])[0])

    # Save one document (record) for this prediction.
    predictions.insert_one({
        "message": request.message,
        "prediction": prediction,
        "created_at": datetime.now(timezone.utc),
    })

    return {
        "message": request.message,
        "prediction": prediction,
    }

@app.get("/history")
def get_history():
    records = predictions.find().sort("created_at", -1).limit(10)

    return [
        {
            "message": record["message"],
            "prediction": record["prediction"],
            "created_at": record["created_at"],
        }
        for record in records
    ]