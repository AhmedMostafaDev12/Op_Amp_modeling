import numpy as np 
import onnxruntime as ort
import joblib
import sys
import os

# Add parent directory to path so 'config' can be found
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import Config


class OpAmpPredictor:
    def __init__(self, cfg=Config):
        self.session = ort.InferenceSession(cfg.ONNX_PATH)
        self.scaler_X = joblib.load(cfg.SCALER_X)
        self.scaler_y = joblib.load(cfg.SCALER_Y)
        print(" ONNX model loaded")

    def predict(self, V_in: float, Rf: float, Rin: float, Vcc: float) -> float:
        X = np.array([[V_in, Rf, Rin, Vcc]], dtype=np.float32)
        X_scaled = self.scaler_X.transform(X).astype(np.float32)
        output = self.session.run(['output'], {'input': X_scaled})[0]
        return float(self.scaler_y.inverse_transform(output)[0][0])
    

if __name__ == '__main__':
    predictor = OpAmpPredictor()

    test_cases = [
        (1.0,  10e3,  2e3,  12.0),
        (2.5,  100e3, 10e3, 12.0),
        (-1.5, 47e3,  10e3,  9.0),
        (0.5,  10e3,  10e3, 15.0),
    ]

    print(f"\n{'V_in':>6} {'Rf':>8} {'Rin':>7} {'Vcc':>5} │ {'Gain':>6} │ {'V_out':>8}")
    print("─" * 55)
    for V_in, Rf, Rin, Vcc in test_cases:
        V_out = predictor.predict(V_in, Rf, Rin, Vcc)
        gain  = -(Rf / Rin)
        print(f"{V_in:>6.2f} {Rf:>8.0f} {Rin:>7.0f} {Vcc:>5.1f} │ {gain:>6.1f} │ {V_out:>8.4f} V")