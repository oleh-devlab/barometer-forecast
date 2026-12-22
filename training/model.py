import torch
from torch import nn

WINDOW = 8
HORIZON = 3
THRESHOLD = 0.5

class Net(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.layer1 = nn.Linear(inputs, 10)
        self.layer2 = nn.Linear(10, 1)

    def forward(self, x):
        x = torch.relu(self.layer1(x))
        return self.layer2(x)