"""Residual tower benchmark: 12 layers with skip connections.

PyTorch equivalent of flodl's `.also()` — manual `x = x + block(x)`.
"""

import torch
import torch.nn as nn


DIM = 1024
NUM_BLOCKS = 12


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(DIM, DIM),
            nn.GELU(),
            nn.LayerNorm(DIM),
        )

    def forward(self, x):
        return x + self.net(x)


class ResidualTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.entry = nn.Linear(DIM, DIM)
        self.blocks = nn.ModuleList([ResidualBlock() for _ in range(NUM_BLOCKS)])
        self.output = nn.Linear(DIM, DIM)

    def forward(self, x):
        x = self.entry(x)
        for block in self.blocks:
            x = block(x)
        return self.output(x)


def run(device, batches_per_epoch=50, batch_size=256, **kwargs):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
    from harness import ADAM_ARMS, adam, adam_arms, best_arm, run_benchmark

    batches = [
        (torch.randn(batch_size, DIM, device=device),
         torch.randn(batch_size, DIM, device=device))
        for _ in range(batches_per_epoch)
    ]

    def run_arm(arm):
        model = ResidualTower().to(device)
        optimizer = adam(arm, model.parameters(), 1e-3, device)
        return run_benchmark("residual_tower", model, batches, device, optimizer, **dict(kwargs))

    return best_arm(adam_arms(device), run_arm, default=ADAM_ARMS[0])
