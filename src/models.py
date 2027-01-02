import torch.nn as nn

class MLP(nn.Module):
    """A simple feed-forward network: 14 sensors in, 1 predicted RUL out."""

    def __init__(self, n_inputs=14):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_inputs, 64), # layer 1: 14 inputs -> 64 neurons
                nn.ReLU(),
                nn.Linear(64, 32), # layer 2: 64 neurons -> 32 neurons
                nn.ReLU(),
                nn.Linear(32, 1) # layer 3: 32 neurons -> 1 number (predicted RUL)
            )

    def forward(self, x):
        return self.net(x)