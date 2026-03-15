import torch 
import torch.nn as nn
import numpy as np 
import os 
import sys
from config import Config 


# __________ CALLBACKS __________________________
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
            print(f" EarlyStopping: no improvement {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.should_stop = True
                print(" EarlyStopping: stopping training")

    
class CheckpointCallback:
        def __init__(self, path, save_freq=10):
            self.path = path
            self.save_freq = save_freq
            self.best_loss = np.inf

        def _build(self, model, optimizer,epoch, scheduler, train_losses, test_losses):
            return {
                'epoch':        epoch,
                'model_state':  model.state_dict(),
                'optimizer':    optimizer.state_dict(),
                'scheduler':    scheduler.state_dict(),
                'train_losses': train_losses,
                'test_losses':  test_losses,
                }
    
        def save_latest(self, model, epoch, optimizer, scheduler, train_losses, test_losses):
            if (epoch+1) % self.save_freq == 0:
                torch.save(
                    self._build(model, optimizer, epoch, scheduler, train_losses, test_losses),
                    self.path.replace('.pth', '_latest.pth')
                )
                print(f" Checkpoint saved (latest) → {self.path.replace('.pth', '_latest.pth')}")

        
        def save_best(self, model, epoch, optimizer, scheduler, train_losses, test_losses, current_loss):
            if current_loss < self.best_loss:
                self.best_loss = current_loss
                torch.save(
                    self._build(model, optimizer, epoch, scheduler, train_losses, test_losses),
                    self.path.replace('.pth', '_best.pth')
                )
                print(f" Checkpoint saved (best) → {self.path.replace('.pth', '_best.pth')}")


        def save_interrupt(self, model, epoch, optimizer, scheduler, train_losses, test_losses):
            torch.save(
                self._build(model, optimizer, epoch, scheduler, train_losses, test_losses),
                self.path.replace('.pth', '_interrupt.pth')
            )
            print(f" Checkpoint saved (interrupt) → {self.path.replace('.pth', '_interrupt.pth')}")


# ___________ Checkpoint loading __________________________

def load_checkpoint(path, model, optimizer, scheduler, device):
    if not os.path.exists(path):
        print(f" No checkpoint found at {path}, starting fresh training")
        return model, optimizer, scheduler, 0, [], []
    
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    scheduler.load_state_dict(checkpoint['scheduler'])

    start_epoch = checkpoint['epoch'] + 1
    train_losses = checkpoint.get('train_losses', [])
    test_losses = checkpoint.get('test_losses', [])

    print(f"   Resumed from epoch {start_epoch} | best loss so far: {min(test_losses):.6f}")
    return model, optimizer, scheduler, start_epoch, train_losses, test_losses
            

# ___________ TRAINING LOOP __________________________

def train(model, train_loader, test_loader, X_test, y_test, cfg=Config):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.5)

    # __________ Callbacks __________________________
    early_stopping = EarlyStopping(
                                patience=cfg.PATIENCE
                                , min_delta=cfg.MIN_DELTA)
    
    checkpoint = CheckpointCallback(
                                path=cfg.MODEL_PATH
                                , save_freq=cfg.SAVE_FREQ)
    

    # ___________ Resume from checkpoint __________________________
    resume_path = cfg.MODEL_PATH.replace('.pth', '_latest.pth')
    model, optimizer, scheduler, start_epoch, train_losses, test_losses = load_checkpoint(resume_path, 
                                                                                          model, 
                                                                                          optimizer, 
                                                                                          scheduler, 
                                                                                          device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    y_test_t  = torch.tensor(y_test, dtype=torch.float32).to(device)

    print(f"  ✔ Training on  : {device}")
    print(f"  ✔ Start epoch  : {start_epoch + 1}")
    print(f"  ✔ Total epochs : {cfg.EPOCHS}")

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

            # _________ Evaluate __________________________
            model.eval()
            with torch.no_grad():
                test_loss = criterion(model(X_test_t),y_test_t).item()

            train_losses.append(np.mean(batch_losses))
            test_losses.append(test_loss)
            scheduler.step()

            if (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1:3d}/{cfg.EPOCHS} | "
                      f"Train Loss: {train_losses[-1]:.6f} | "
                      f"Test Loss:  {test_loss:.6f}")
        
        # _________ Callbacks __________________________
            checkpoint.save_latest(model, epoch, optimizer, scheduler, train_losses, test_losses)
            checkpoint.save_best(model, epoch, optimizer, scheduler, train_losses, test_losses, test_loss)
            early_stopping(test_loss)

            if early_stopping.should_stop:
                print(f"Early stopping triggered at epoch {epoch+1}")
                break

    # Save final interrupt checkpoint
    except KeyboardInterrupt:
        print(' \n Training interrupted!')
        checkpoint.save_interrupt(model, epoch, optimizer, scheduler, train_losses, test_losses)
        sys.exit(0)

    return model, train_losses, test_losses, device