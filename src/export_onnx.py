import os
import torch
import joblib


def export_onnx(model, scaler_X, scaler_y, input_dim, onnx_path,
                scaler_x_path, scaler_y_path):
    model.eval()
    os.makedirs(os.path.dirname(onnx_path) or '.', exist_ok=True)

    device = next(model.parameters()).device
    dummy_input = torch.randn(1, input_dim).to(device)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names  = ['input'],
        output_names = ['output'],
        dynamic_axes = {'input': {0: 'batch_size'},
                        'output': {0: 'batch_size'}},
        opset_version = 13,
    )

    joblib.dump(scaler_X, scaler_x_path)
    joblib.dump(scaler_y, scaler_y_path)

    print(f"   ONNX -> {onnx_path}")
    print(f"   scaler_X -> {scaler_x_path}")
    print(f"   scaler_y -> {scaler_y_path}")
