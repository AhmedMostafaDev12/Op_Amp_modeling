import torch
import joblib
import os
from config import Config


def export_onnx(model, scaler_X, scaler_y, cfg=Config):
    model.eval()
    os.makedirs('outputs', exist_ok=True)

    device = next(model.parameters()).device
    dummy_input = torch.randn(1, 4).to(device)

    torch.onnx.export(
        model,
        dummy_input,
        cfg.ONNX_PATH,
        input_names   = ['input'],
        output_names  = ['output'],
        dynamic_axes  = {
            'input':  {0: 'batch_size'},
            'output': {0: 'batch_size'}
        },
        opset_version = 13
    )

    joblib.dump(scaler_X, cfg.SCALER_X)
    joblib.dump(scaler_y, cfg.SCALER_Y)

    print(f"✔ ONNX model saved  → {cfg.ONNX_PATH}")
    print(f"✔ scaler_X saved    → {cfg.SCALER_X}")
    print(f"✔ scaler_y saved    → {cfg.SCALER_Y}")