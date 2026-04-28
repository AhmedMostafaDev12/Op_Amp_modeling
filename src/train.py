import os
import sys
import numpy as np
import torch
import torch.nn as nn
from config import Config


# ── Callbacks ─────────────────────────────────────────────────────
class EarlyStopping:
    def __init__(self, patience, min_delta):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = np.inf
        self.should_stop = False

    def __call__(self, current_loss):
        if current_loss < self.best_loss - self.min_delta:
            self.best_loss = current_loss
            self.counter = 0
        else:
            self.counter += 1
            print(f"   EarlyStopping: no improvement {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.should_stop = True
                print("   EarlyStopping: stopping training")


class CheckpointCallback:
    def __init__(self, path, save_freq=10):
        self.path = path
        self.save_freq = save_freq
        self.best_loss = np.inf

    def _build(self, model, optimizer, epoch, scheduler, train_losses, test_losses):
        return {
            'epoch':        epoch,
            'model_state':  model.state_dict(),
            'optimizer':    optimizer.state_dict(),
            'scheduler':    scheduler.state_dict(),
            'train_losses': train_losses,
            'test_losses':  test_losses,
        }

    def save_latest(self, model, epoch, optimizer, scheduler, train_losses, test_losses):
        if (epoch + 1) % self.save_freq == 0:
            torch.save(
                self._build(model, optimizer, epoch, scheduler, train_losses, test_losses),
                self.path.replace('.pth', '_latest.pth'),
            )

    def save_best(self, model, epoch, optimizer, scheduler, train_losses, test_losses, current_loss):
        if current_loss < self.best_loss:
            self.best_loss = current_loss
            torch.save(
                self._build(model, optimizer, epoch, scheduler, train_losses, test_losses),
                self.path.replace('.pth', '_best.pth'),
            )

    def save_interrupt(self, model, epoch, optimizer, scheduler, train_losses, test_losses):
        torch.save(
            self._build(model, optimizer, epoch, scheduler, train_losses, test_losses),
            self.path.replace('.pth', '_interrupt.pth'),
        )


def load_checkpoint(path, model, optimizer, scheduler, device):
    if not os.path.exists(path):
        print(f"   no checkpoint at {path}, fresh start")
        return model, optimizer, scheduler, 0, [], []

    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    start_epoch = ckpt['epoch'] + 1
    train_losses = ckpt.get('train_losses', [])
    test_losses  = ckpt.get('test_losses', [])
    print(f"   resumed from epoch {start_epoch} | best loss so far: {min(test_losses):.6f}")
    return model, optimizer, scheduler, start_epoch, train_losses, test_losses


# ── Training loop ─────────────────────────────────────────────────
def train(model, train_loader, test_loader, X_test, y_test, model_path, cfg=Config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    early_stopping = EarlyStopping(patience=cfg.PATIENCE, min_delta=cfg.MIN_DELTA)
    checkpoint     = CheckpointCallback(path=model_path, save_freq=cfg.SAVE_FREQ)

    resume_path = model_path.replace('.pth', '_latest.pth')
    model, optimizer, scheduler, start_epoch, train_losses, test_losses = load_checkpoint(
        resume_path, model, optimizer, scheduler, device
    )

    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).to(device)

    print(f"   device={device} | epochs {start_epoch + 1} -> {cfg.EPOCHS}")

    epoch = start_epoch
    try:
        for epoch in range(start_epoch, cfg.EPOCHS):
            model.train()
            batch_losses = []
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                optimizer.zero_grad()
                loss = criterion(model(X_batch), y_batch)
                loss.backward()
                optimizer.step()
                batch_losses.append(loss.item())

            model.eval()
            with torch.no_grad():
                test_loss = criterion(model(X_test_t), y_test_t).item()

            train_losses.append(np.mean(batch_losses))
            test_losses.append(test_loss)
            scheduler.step()

            if (epoch + 1) % 5 == 0:
                print(f"   epoch {epoch+1:3d}/{cfg.EPOCHS} | "
                      f"train {train_losses[-1]:.6f} | test {test_loss:.6f}")

            checkpoint.save_latest(model, epoch, optimizer, scheduler, train_losses, test_losses)
            checkpoint.save_best(model, epoch, optimizer, scheduler, train_losses, test_losses, test_loss)
            early_stopping(test_loss)
            if early_stopping.should_stop:
                print(f"   early stopping at epoch {epoch+1}")
                break

    except KeyboardInterrupt:
        print('\n   training interrupted')
        checkpoint.save_interrupt(model, epoch, optimizer, scheduler, train_losses, test_losses)
        sys.exit(0)

    return model, train_losses, test_losses, device
