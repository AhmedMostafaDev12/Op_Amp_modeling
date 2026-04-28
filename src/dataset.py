import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from config import Config


class OpAmpDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def load_data(variant: str, cfg=Config):
    spec = cfg.VARIANTS[variant]
    df = pd.read_csv(cfg.data_path(variant))

    X = df[spec['inputs']].values
    y = df[[spec['target']]].values

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.SEED,
    )

    train_loader = DataLoader(
        OpAmpDataset(X_train, y_train),
        batch_size=cfg.BATCH_SIZE,
        shuffle=True,
    )
    test_loader = DataLoader(
        OpAmpDataset(X_test, y_test),
        batch_size=cfg.BATCH_SIZE,
    )

    print(f"  [{variant}] train={len(X_train)} test={len(X_test)} input_dim={X.shape[1]}")
    return train_loader, test_loader, X_test, y_test, scaler_X, scaler_y
