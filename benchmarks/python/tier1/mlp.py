"""MLP benchmark: Linear -> GELU -> LayerNorm, 5 layers."""

import torch
import torch.nn as nn


DIM = 1024
HIDDEN = 2048


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(DIM, HIDDEN),
            nn.GELU(),
            nn.LayerNorm(HIDDEN),
            nn.Linear(HIDDEN, HIDDEN),
            nn.GELU(),
            nn.LayerNorm(HIDDEN),
            nn.Linear(HIDDEN, HIDDEN),
            nn.GELU(),
            nn.LayerNorm(HIDDEN),
            nn.Linear(HIDDEN, HIDDEN),
            nn.GELU(),
            nn.LayerNorm(HIDDEN),
            nn.Linear(HIDDEN, DIM),
        )

    def forward(self, x):
        return self.net(x)


def run(device, batches_per_epoch=50, batch_size=256, captured=False, **kwargs):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
    from harness import ADAM_ARMS, GRAPH_ADAM, adam, adam_arms, best_arm, run_benchmark

    batches = [
        (torch.randn(batch_size, DIM, device=device),
         torch.randn(batch_size, DIM, device=device))
        for _ in range(batches_per_epoch)
    ]

    if captured:
        # PyTorch's faster kernel for these large tensors.
        model = MLP().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, **GRAPH_ADAM, fused=True)
        return run_benchmark("mlp_graph", model, batches, device, optimizer,
                             captured=True, **kwargs)

    def run_arm(arm):
        model = MLP().to(device)
        optimizer = adam(arm, model.parameters(), 1e-3, device)
        return run_benchmark("mlp", model, batches, device, optimizer, **dict(kwargs))

    return best_arm(adam_arms(device), run_arm, default=ADAM_ARMS[0])
