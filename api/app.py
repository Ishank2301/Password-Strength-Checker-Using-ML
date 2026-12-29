from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
from pathlib import Path

app = FastAPI(title="Password Strength API")

# Load trained pipeline:
model = joblib.load(Path(__file__).resolve().parents[1] / "models/lr_password_pipeline.pkl")

# Mapping the Labels:]
LABEL_MAP = {
    0: "Weak",
    1: "Medium",
    2: "Strong",
}


# Request schema:
class PasswordRequest(BaseModel):
    password: str = Field(min_length=1, max_length=256)


@app.get("/")
def home():
    return {"message": "Password Strength API is running"}


@app.post("/predict")
def predict_strength(request: PasswordRequest):
    password = request.password
    prediction = model.predict([password])[0]
    probabilities = model.predict_proba([password])[0]
    confidence = float(max(probabilities))

    return {
        "strength": LABEL_MAP[prediction],
        "confidence": round(confidence, 3),
    }
