import torch
import numpy as np
import matplotlib.pyplot as plt
import os
from config import Config
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError, R2Score


def evaluate(model, X_test, y_test, scaler_y, train_losses, test_losses, device, cfg=Config):
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(
            torch.tensor(X_test, dtype=torch.float32).to(device)
        ).cpu().numpy()

    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_true = scaler_y.inverse_transform(y_test)

    # ── Metrics ───────────────────────────────────────────────────
    y_pred_t = torch.tensor(y_pred.flatten(), dtype=torch.float32)
    y_true_t = torch.tensor(y_true.flatten(), dtype=torch.float32)

    mse_metric = MeanSquaredError(squared=False)
    mae_metric = MeanAbsoluteError()
    r2_metric  = R2Score()

    rmse = mse_metric(y_pred_t, y_true_t).item()
    mae  = mae_metric(y_pred_t, y_true_t).item()
    r2   = r2_metric(y_pred_t,  y_true_t).item()

    print(f"\n✔ RMSE : {rmse:.4f} V")
    print(f"✔ MAE  : {mae:.4f} V")
    print(f"✔ R²   : {r2:.4f}")

    # ── Plots ─────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # Plot 1: Loss curve
    axes[0].plot(train_losses, label='Train Loss')
    axes[0].plot(test_losses,  label='Test Loss')
    axes[0].set_title('Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('MSE Loss')
    axes[0].legend()
    axes[0].grid(True)

    # Plot 2: Predicted vs Actual
    axes[1].scatter(y_true[:500], y_pred[:500], alpha=0.4, s=10, color='steelblue')
    axes[1].plot([-15, 15], [-15, 15], 'r--', linewidth=1.5, label='Perfect fit')
    axes[1].set_title('Predicted vs Actual')
    axes[1].set_xlabel('Actual V_out (V)')
    axes[1].set_ylabel('Predicted V_out (V)')
    axes[1].legend()
    axes[1].grid(True)

    # Plot 3: Error distribution
    errors = (y_true - y_pred).flatten()
    axes[2].hist(errors, bins=60, color='steelblue', edgecolor='white', linewidth=0.3)
    axes[2].set_title('Error Distribution')
    axes[2].set_xlabel('Error (V)')
    axes[2].set_ylabel('Count')
    axes[2].grid(True)

    plt.tight_layout()
    os.makedirs('outputs', exist_ok=True)
    plt.savefig(cfg.PLOT_PATH, dpi=150)
    print(f"✔ Plot saved → {cfg.PLOT_PATH}")
    return rmse, mae, r2