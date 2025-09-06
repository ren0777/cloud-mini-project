import os, joblib, json
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_DIR = os.getenv("MODEL_DIR", "/models")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
META_PATH  = os.path.join(MODEL_DIR, "meta.json")

app = FastAPI(title="Diabetes Predictor API")

model = joblib.load(MODEL_PATH)
with open(META_PATH) as f:
    meta = json.load(f)
FEATURES = meta["features"]

class Patient(BaseModel):
    Pregnancies: float
    Glucose: float
    BloodPressure: float
    SkinThickness: float
    Insulin: float
    BMI: float
    DiabetesPedigreeFunction: float
    Age: float

@app.get("/")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(p: Patient):
    x = [[getattr(p, k) for k in FEATURES]]
    y = model.predict(x)[0]
    proba = getattr(model, "predict_proba", lambda X: [[0,0]])(x)[0]
    return {"prediction": int(y), "probability": float(max(proba))}
