from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import numpy as np
import onnxruntime as ort
import joblib
from config import Config

cfg = Config()

app = FastAPI(
    title       = "OpAmp AI",
    description = "Inverting amplifier output predictor — powered by ONNX",
    version     = "1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# ── Load model once at startup ────────────────────────────────────
session  = None
scaler_X = None
scaler_y = None

@app.on_event("startup")
def load_model():
    global session, scaler_X, scaler_y
    session  = ort.InferenceSession(cfg.ONNX_PATH)
    scaler_X = joblib.load(cfg.SCALER_X)
    scaler_y = joblib.load(cfg.SCALER_Y)
    print("✔ ONNX model loaded and ready")

# ── Schemas ───────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    V_in: float = Field(..., example=1.0,   description="Input voltage (V)")
    Rf:   float = Field(..., example=10000, description="Feedback resistor (Ω)")
    Rin:  float = Field(..., example=2000,  description="Input resistor (Ω)")
    Vcc:  float = Field(..., example=12.0,  description="Supply voltage (V)")

class PredictResponse(BaseModel):
    V_out:     float
    gain:      float
    saturated: bool
    message:   str

# ── Endpoints ─────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "running", "model": "OpAmp Inverting Amplifier"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if req.Rf <= 0 or req.Rin <= 0:
        raise HTTPException(status_code=422, detail="Rf and Rin must be positive")
    if req.Vcc <= 0:
        raise HTTPException(status_code=422, detail="Vcc must be positive")

    X        = np.array([[req.V_in, req.Rf, req.Rin, req.Vcc]], dtype=np.float32)
    X_scaled = scaler_X.transform(X).astype(np.float32)
    output   = session.run(['output'], {'input': X_scaled})[0]
    V_out    = float(scaler_y.inverse_transform(output)[0][0])

    gain      = -(req.Rf / req.Rin)
    saturated = abs(V_out) >= req.Vcc * 0.98

    return PredictResponse(
        V_out     = round(V_out, 4),
        gain      = round(gain, 3),
        saturated = saturated,
        message   = "Clipping at supply limit" if saturated else "Normal operation"
    )

@app.post("/predict/batch")
def predict_batch(requests: list[PredictRequest]):
    if len(requests) > 1000:
        raise HTTPException(status_code=422, detail="Max batch size is 1000")

    X = np.array([
        [r.V_in, r.Rf, r.Rin, r.Vcc] for r in requests
    ], dtype=np.float32)

    X_scaled = scaler_X.transform(X).astype(np.float32)
    outputs  = session.run(['output'], {'input': X_scaled})[0]
    V_outs   = scaler_y.inverse_transform(outputs).flatten()

    return [
        {
            "V_out":     round(float(V_outs[i]), 4),
            "gain":      round(-(requests[i].Rf / requests[i].Rin), 3),
            "saturated": abs(V_outs[i]) >= requests[i].Vcc * 0.98
        }
        for i in range(len(requests))
    ]