import os
import torch
import matplotlib.pyplot as plt
from torchmetrics.regression import MeanSquaredError, MeanAbsoluteError, R2Score


def evaluate(model, X_test, y_test, scaler_y, train_losses, test_losses,
             device, plot_path):
    model.eval()
    with torch.no_grad():
        y_pred_scaled = model(
            torch.tensor(X_test, dtype=torch.float32).to(device)
        ).cpu().numpy()

    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_true = scaler_y.inverse_transform(y_test)

    y_pred_t = torch.tensor(y_pred.flatten(), dtype=torch.float32)
    y_true_t = torch.tensor(y_true.flatten(), dtype=torch.float32)

    rmse = MeanSquaredError(squared=False)(y_pred_t, y_true_t).item()
    mae  = MeanAbsoluteError()(y_pred_t, y_true_t).item()
    r2   = R2Score()(y_pred_t, y_true_t).item()

    print(f"   RMSE {rmse:.4f} V | MAE {mae:.4f} V | R^2 {r2:.4f}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    axes[0].plot(train_losses, label='Train')
    axes[0].plot(test_losses,  label='Test')
    axes[0].set_title('Training Loss');  axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('MSE')
    axes[0].legend(); axes[0].grid(True)

    n = min(500, len(y_true))
    lo, hi = float(y_true.min()), float(y_true.max())
    axes[1].scatter(y_true[:n], y_pred[:n], alpha=0.4, s=10, color='steelblue')
    axes[1].plot([lo, hi], [lo, hi], 'r--', linewidth=1.5, label='y = x')
    axes[1].set_title('Predicted vs Actual'); axes[1].set_xlabel('Actual'); axes[1].set_ylabel('Predicted')
    axes[1].legend(); axes[1].grid(True)

    errors = (y_true - y_pred).flatten()
    axes[2].hist(errors, bins=60, color='steelblue', edgecolor='white', linewidth=0.3)
    axes[2].set_title('Error Distribution'); axes[2].set_xlabel('Error (V)'); axes[2].set_ylabel('Count')
    axes[2].grid(True)

    plt.tight_layout()
    os.makedirs(os.path.dirname(plot_path) or '.', exist_ok=True)
    plt.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"   plot -> {plot_path}")

    return rmse, mae, r2
