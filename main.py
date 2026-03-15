import torch
import os
from config import Config
from src.dataset import load_data
from src.model import OpAmpNet
from src.train import train
from src.evaluate import evaluate
from src.export_onnx import export_onnx

cfg = Config()


# ── Step 2: Load & preprocess ─────────────────────────────────────
print("\n── Step 2: Loading data ─────────────────────────────────────")
train_loader, test_loader, X_test, y_test, scaler_X, scaler_y = load_data(cfg)

# ── Step 3: Train ─────────────────────────────────────────────────
print("\n── Step 3: Training ─────────────────────────────────────────")
model = OpAmpNet()
model, train_losses, test_losses, device = train(
    model, train_loader, test_loader, X_test, y_test, cfg
)

# ── Step 4: Evaluate ──────────────────────────────────────────────
print("\n── Step 4: Evaluating ───────────────────────────────────────")
evaluate(model, X_test, y_test, scaler_y, train_losses, test_losses, device, cfg)

# ── Step 5: Save PyTorch model ────────────────────────────────────
print("\n── Step 5: Saving PyTorch model ─────────────────────────────")
os.makedirs('outputs', exist_ok=True)
torch.save({
    'epoch':       cfg.EPOCHS,
    'model_state': model.state_dict(),
    'scaler_X':    scaler_X,
    'scaler_y':    scaler_y,
}, cfg.MODEL_PATH)
print(f"✔ PyTorch model saved → {cfg.MODEL_PATH}")

# ── Step 6: Export ONNX ───────────────────────────────────────────
print("\n── Step 6: Exporting to ONNX ────────────────────────────────")
export_onnx(model, scaler_X, scaler_y, cfg)

print("\n✅ All done!")
print(f"   PyTorch → {cfg.MODEL_PATH}")
print(f"   ONNX    → {cfg.ONNX_PATH}")
print(f"   Plots   → {cfg.PLOT_PATH}")