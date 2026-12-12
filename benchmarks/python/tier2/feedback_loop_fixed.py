"""Fixed-iteration feedback loop: encoder -> loop(refine, N) -> decoder.

Always runs exactly MAX_ITER iterations with no halt check and no GPU->CPU
sync per iteration, which isolates the framework's own cost of looping. The
loop_until row (loops.py) is the same model with a condition read on the host
each pass.
"""

import torch
import torch.nn as nn


DIM = 512
MAX_ITER = 10


class RefineBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(DIM, DIM),
            nn.GELU(),
            nn.LayerNorm(DIM),
        )

    def forward(self, x):
        return x + self.net(x)


class FeedbackFixed(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(DIM, DIM),
            nn.GELU(),
            nn.LayerNorm(DIM),
        )
        self.refine = RefineBlock()
        self.decoder = nn.Linear(DIM, DIM)

    def forward(self, x):
        x = self.encoder(x)
        for _ in range(MAX_ITER):
            x = self.refine(x)
        return self.decoder(x)


def run(device, batches_per_epoch=50, batch_size=128, captured=False, **kwargs):
    import sys
    sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
    from harness import GRAPH_ADAM, run_benchmark

    model = FeedbackFixed().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, **(GRAPH_ADAM if captured else {}))

    batches = [
        (torch.randn(batch_size, DIM, device=device),
         torch.randn(batch_size, DIM, device=device))
        for _ in range(batches_per_epoch)
    ]

    name = "feedback_fixed_graph" if captured else "feedback_fixed"
    return run_benchmark(name, model, batches, device, optimizer, captured=captured, **kwargs)
