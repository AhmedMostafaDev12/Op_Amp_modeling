import torch.nn as nn


class OpAmpNet(nn.Module):
    """Tiny MLP — variants are essentially linear with saturation, so two
    hidden layers are plenty. Width = max(32, 8*input_dim)."""

    def __init__(self, input_dim: int, hidden: int = 64):
        super().__init__()
        h = max(hidden, 8 * input_dim)
        self.net = nn.Sequential(
            nn.Linear(input_dim, h), nn.ReLU(),
            nn.Linear(h,        h), nn.ReLU(),
            nn.Linear(h,        1),
        )

    def forward(self, x):
        return self.net(x)
