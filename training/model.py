import torch
from torch import nn

WINDOW = 8
HORIZON = 3
THRESHOLD = 0.24
HIDDEN = 16


class Net(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.hidden = nn.Linear(inputs, HIDDEN)
        self.output = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        x = torch.relu(self.hidden(x))
        return self.output(x)