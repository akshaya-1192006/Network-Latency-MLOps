from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

ROOT=Path(__file__).resolve().parents[1]
MODEL_PATH=ROOT/"models"/"final_model_pipeline.pkl"
if not MODEL_PATH.exists():
    raise RuntimeError("Model file missing. Run python src/train.py first.")
model=joblib.load(MODEL_PATH)

app=FastAPI(title="Network Latency Breach Prediction API",version="1.0.0")

class NetworkRecord(BaseModel):
    model_config=ConfigDict(extra="forbid")
    record_id: str = "API_RECORD"
    concurrent_sessions: int = Field(ge=20,le=1000)
    uplink_utilization: float = Field(ge=10,le=100)
    available_capacity: float
    packet_loss: float
    background_traffic: float = Field(ge=0,le=300)
    access_point_load: float = Field(ge=10,le=100)
    redundancy_available: int = Field(ge=0,le=1)
    exam_session: int = Field(ge=0,le=1)

@app.get("/health")
def health():
    return {"status":"healthy","model_loaded":True}

@app.post("/predict")
def predict(record: NetworkRecord):
    if record.available_capacity <= 0:
        raise HTTPException(status_code=422,detail="available_capacity must be positive")
    if not 0 <= record.packet_loss <= 8:
        raise HTTPException(status_code=422,detail="packet_loss must be between 0 and 8")
    row=record.model_dump()
    record_id=row.pop("record_id")
    pred=int(model.predict(pd.DataFrame([row]))[0])
    return {
        "record_id":record_id,
        "prediction":pred,
        "result":"Latency Breach Risk" if pred==1 else "Network Stable"
    }
