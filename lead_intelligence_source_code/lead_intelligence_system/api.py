"""FastAPI prediction endpoint. Run: uvicorn api:app --reload"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent))
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
from src.data import load_or_create_data, feature_columns
from src.model import train_models, save_model, load_model
from src.engine import engagement_status, recommendation

app = FastAPI(title="Lead Intelligence Prediction API", version="1.0.0")
MODEL_PATH = "models/lead_model.joblib"
model = load_model(MODEL_PATH)
if model is None:
    training = train_models(load_or_create_data())
    model = training["model"]
    save_model(model, MODEL_PATH)

class LeadInput(BaseModel):
    call_duration_min: float = Field(ge=0, le=180)
    response_time_hours: float = Field(ge=0, le=720)
    message_engagement: int = Field(ge=0, le=100)
    enquiry_category: str
    followup_count: int = Field(ge=0, le=50)
    days_since_activity: int = Field(ge=0, le=365)
    website_visits: int = Field(ge=0, le=100)
    email_opens: int = Field(ge=0, le=100)
    previous_interactions: int = Field(ge=0, le=100)
    preferred_channel: str

@app.get("/health")
def health():
    return {"status":"ok", "model_loaded": model is not None}

@app.post("/predict")
def predict(lead: LeadInput):
    row = pd.DataFrame([lead.model_dump()])
    try:
        probability = float(model.predict_proba(row[feature_columns()])[0,1])
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    priority = "High" if probability >= .70 else ("Medium" if probability >= .40 else "Low")
    status = engagement_status(lead.days_since_activity, lead.message_engagement)
    return {"conversion_probability":round(probability,4), "priority":priority,
            "engagement_status":status, "reactivation_recommendation":recommendation(lead.model_dump(), probability)}
