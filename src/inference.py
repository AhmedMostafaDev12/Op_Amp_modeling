"""CLI / programmatic inference helper — variant-aware."""
import os
import sys
from typing import Dict

import joblib
import numpy as np
import onnxruntime as ort

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class OpAmpPredictor:
    def __init__(self, cfg=Config):
        self.cfg = cfg
        self._cache: Dict[str, dict] = {}

    def _load(self, variant: str):
        if variant in self._cache:
            return self._cache[variant]
        if variant not in self.cfg.VARIANTS:
            raise ValueError(f"unknown variant '{variant}'. "
                             f"known: {list(self.cfg.VARIANTS)}")
        bundle = {
            'session':  ort.InferenceSession(self.cfg.onnx_path(variant)),
            'scaler_X': joblib.load(self.cfg.scaler_x_path(variant)),
            'scaler_y': joblib.load(self.cfg.scaler_y_path(variant)),
            'inputs':   self.cfg.VARIANTS[variant]['inputs'],
        }
        self._cache[variant] = bundle
        return bundle

    def predict(self, variant: str, **params) -> float:
        b = self._load(variant)
        row = [float(params[k]) for k in b['inputs']]
        X = np.array([row], dtype=np.float32)
        Xs = b['scaler_X'].transform(X).astype(np.float32)
        ys = b['session'].run(['output'], {'input': Xs})[0]
        return float(b['scaler_y'].inverse_transform(ys)[0][0])


if __name__ == '__main__':
    p = OpAmpPredictor()

    cases = [
        ('inverting',     dict(V_in=1.0,  Rf=10e3, Rin=2e3,  Vcc=12.0)),
        ('non_inverting', dict(V_in=1.0,  Rf=10e3, Rin=2e3,  Vcc=12.0)),
        ('buffer',        dict(V_in=2.5,  Vcc=12.0)),
        ('summing',       dict(V1=0.5, V2=1.0, R1=10e3, R2=10e3, Rf=20e3, Vcc=12.0)),
        ('difference',    dict(V1=0.5, V2=1.5, R1=10e3, R2=20e3, Rf=20e3, Vcc=12.0)),
        ('comparator',    dict(V_plus=1.2, V_minus=0.8, Vcc=12.0)),
    ]
    for variant, params in cases:
        try:
            v = p.predict(variant, **params)
            print(f"  {variant:14s} -> V_out = {v:+.4f} V    {params}")
        except FileNotFoundError as e:
            print(f"  {variant:14s} -> [model not trained yet] {e}")
