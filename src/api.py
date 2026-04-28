"""FastAPI app — multi-variant op-amp inference.

The request schema is:
    { "variant": "inverting", "params": { "V_in": 1.0, ... } }

`/variants` lists what's available and the inputs each one expects.
"""
from typing import Any, Dict, List

import joblib
import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import Config

cfg = Config()

app = FastAPI(
    title       = "OpAmp AI",
    description = "Op-amp output predictor (multi-variant) — powered by ONNX",
    version     = "2.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"],
)


# ── Per-variant artifact registry ─────────────────────────────────
class VariantArtifacts:
    def __init__(self, name: str):
        self.name      = name
        self.spec      = cfg.VARIANTS[name]
        self.session   = ort.InferenceSession(cfg.onnx_path(name))
        self.scaler_X  = joblib.load(cfg.scaler_x_path(name))
        self.scaler_y  = joblib.load(cfg.scaler_y_path(name))
        self.inputs    = self.spec['inputs']

    def predict(self, params: Dict[str, float]) -> float:
        try:
            row = [float(params[k]) for k in self.inputs]
        except KeyError as e:
            raise HTTPException(422, f"missing field: {e.args[0]}")
        X = np.array([row], dtype=np.float32)
        X_scaled = self.scaler_X.transform(X).astype(np.float32)
        y_scaled = self.session.run(['output'], {'input': X_scaled})[0]
        return float(self.scaler_y.inverse_transform(y_scaled)[0][0])

    def predict_batch(self, rows: List[Dict[str, float]]) -> np.ndarray:
        X = np.array([[float(r[k]) for k in self.inputs] for r in rows],
                     dtype=np.float32)
        X_scaled = self.scaler_X.transform(X).astype(np.float32)
        y_scaled = self.session.run(['output'], {'input': X_scaled})[0]
        return self.scaler_y.inverse_transform(y_scaled).flatten()


REGISTRY: Dict[str, VariantArtifacts] = {}


# ── Variant-specific helpers (gain + saturation) ──────────────────
def derived(variant: str, p: Dict[str, float], V_out: float):
    Vcc = float(p.get('Vcc', 0.0))
    saturated = Vcc > 0 and abs(V_out) >= Vcc * 0.98

    if variant == 'inverting':
        gain = -(p['Rf'] / p['Rin'])
    elif variant == 'non_inverting':
        gain = 1.0 + (p['Rf'] / p['Rin'])
    elif variant == 'buffer':
        gain = 1.0
    elif variant == 'summing':
        gain = -p['Rf'] / p['R1']                # gain on V1; symmetric for V2
    elif variant == 'difference':
        gain = p['R2'] / p['R1']
    elif variant == 'comparator':
        gain = float('inf')
    else:
        gain = float('nan')

    return gain, saturated


# ── Lifecycle ─────────────────────────────────────────────────────
@app.on_event("startup")
def load_models():
    for name in cfg.VARIANTS:
        try:
            REGISTRY[name] = VariantArtifacts(name)
            print(f"   loaded {name}")
        except Exception as e:
            print(f"   skipped {name}: {e}")


# ── Schemas ───────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    variant: str = Field(..., examples=["inverting"])
    params:  Dict[str, float] = Field(..., examples=[{"V_in": 1.0, "Rf": 10000, "Rin": 2000, "Vcc": 12.0}])


class PredictResponse(BaseModel):
    variant:   str
    V_out:     float
    gain:      float
    saturated: bool
    message:   str


class BatchRequest(BaseModel):
    variant: str
    items:   List[Dict[str, float]]


# ── Endpoints ─────────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "running", "variants": list(REGISTRY.keys())}


@app.get("/health")
def health():
    return {"status": "ok", "loaded": list(REGISTRY.keys())}


@app.get("/variants")
def variants() -> Dict[str, Any]:
    """Schema discovery: tells the UI what fields each variant expects."""
    return {name: {"inputs": art.inputs, "loaded": True}
            for name, art in REGISTRY.items()}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    art = REGISTRY.get(req.variant)
    if art is None:
        raise HTTPException(404, f"variant '{req.variant}' not loaded")

    V_out = art.predict(req.params)
    gain, saturated = derived(req.variant, req.params, V_out)

    return PredictResponse(
        variant   = req.variant,
        V_out     = round(V_out, 4),
        gain      = gain if np.isfinite(gain) else 1e9,
        saturated = saturated,
        message   = "Clipping at supply limit" if saturated else "Normal operation",
    )


@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    art = REGISTRY.get(req.variant)
    if art is None:
        raise HTTPException(404, f"variant '{req.variant}' not loaded")
    if len(req.items) > 1000:
        raise HTTPException(422, "max batch size is 1000")

    V_outs = art.predict_batch(req.items)
    out = []
    for params, V_out in zip(req.items, V_outs):
        gain, saturated = derived(req.variant, params, float(V_out))
        out.append({
            "V_out":     round(float(V_out), 4),
            "gain":      gain if np.isfinite(gain) else 1e9,
            "saturated": saturated,
        })
    return out
