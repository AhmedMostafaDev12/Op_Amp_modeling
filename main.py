import os
import sys
import torch
from config import Config
from src.dataset import load_data
from src.model import OpAmpNet
from src.train import train
from src.evaluate import evaluate
from src.export_onnx import export_onnx

cfg = Config()


def run(variant: str):
    print(f"\n========== {variant.upper()} ==========")
    train_loader, test_loader, X_test, y_test, scaler_X, scaler_y = load_data(variant, cfg)

    input_dim = X_test.shape[1]
    model = OpAmpNet(input_dim=input_dim)

    model_path = cfg.model_path(variant)
    plot_path  = cfg.plot_path(variant)

    model, train_losses, test_losses, device = train(
        model, train_loader, test_loader, X_test, y_test, model_path, cfg
    )

    evaluate(model, X_test, y_test, scaler_y,
             train_losses, test_losses, device, plot_path)

    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    torch.save({
        'epoch':       cfg.EPOCHS,
        'model_state': model.state_dict(),
        'scaler_X':    scaler_X,
        'scaler_y':    scaler_y,
        'input_dim':   input_dim,
    }, model_path)

    export_onnx(model, scaler_X, scaler_y, input_dim,
                cfg.onnx_path(variant),
                cfg.scaler_x_path(variant),
                cfg.scaler_y_path(variant))


if __name__ == '__main__':
    targets = sys.argv[1:] or list(cfg.VARIANTS.keys())
    for v in targets:
        if v not in cfg.VARIANTS:
            print(f"!! unknown variant '{v}', skipping. known: {list(cfg.VARIANTS)}")
            continue
        run(v)
    print("\n done.")
