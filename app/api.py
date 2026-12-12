# app/api.py  (FastAPI endpoint)
# Run from the project root:  uvicorn app.api:app --reload
# or from inside app/:         uvicorn api:app --reload --host 0.0.0.0 --port 8000
# Interactive docs: http://127.0.0.1:8000/docs
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "best_model.pkl"
FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]

app = FastAPI(title="House Price Prediction API")

if not MODEL_PATH.exists():
    raise RuntimeError(f"Model not found at {MODEL_PATH}. Run `python -m src.train` first.")
model = joblib.load(MODEL_PATH)


class HouseFeatures(BaseModel):
    MedInc: float = Field(..., description="Median income in block group (10k USD)", examples=[5.0])
    HouseAge: float = Field(..., description="Median house age (years)", examples=[20])
    AveRooms: float = Field(..., description="Average rooms per household", examples=[5.0])
    AveBedrms: float = Field(..., description="Average bedrooms per household", examples=[1.0])
    Population: float = Field(..., description="Block group population", examples=[800])
    AveOccup: float = Field(..., description="Average household members", examples=[3.0])
    Latitude: float = Field(..., examples=[36.5])
    Longitude: float = Field(..., examples=[-119.0])


@app.get("/")
def health():
    return {"status": "ok", "model": type(model).__name__}


@app.post("/predict")
def predict(features: HouseFeatures):
    try:
        # Build the row in the exact column order the model was trained on
        x = pd.DataFrame([[getattr(features, f) for f in FEATURES]], columns=FEATURES)
        prediction = float(model.predict(x)[0])
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=str(e))
    # Target is in units of 100,000 USD
    return {"predicted_price": prediction * 100000}
