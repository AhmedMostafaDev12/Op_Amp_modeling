import torch.nn as nn

class OpAmpNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4,   64),  nn.ReLU(),
            nn.Linear(64, 128),  nn.ReLU(),
            nn.Linear(128, 64),  nn.ReLU(),
            nn.Linear(64,  32),  nn.ReLU(),
            nn.Linear(32,   1)
        )

    def forward(self, x):
        return self.net(x)