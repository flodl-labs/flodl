"""Loop rows beyond a fixed count: a condition read on the host, a per-sample
mask, a depth that changes per step, and a looped transformer with a readout
after every pass.

The two frameworks must run the same number of passes for a row to compare
anything, so every condition here is a real one (a tensor read each pass)
arranged to stop at a pass that does not depend on the weights.

flodl equivalents: benchmarks/src/tier2/loops.rs.
"""

import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
import harness  # noqa: E402

UNTIL_PASSES = 10
BUDGET = 32
DEPTHS = (4, 8, 12, 16)

# (batch, dim, layers, batches_per_epoch, fused Adam): a launch-bound size,
# where the loop's own cost shows, and a compute-bound one, where the body
# dominates.
#
# Adam runs with whichever kernel is faster for PyTorch at that size, so a
# row measures the loop and not the optimizer: the default on the light
# size (fused is about 7% slower there), fused on the heavy one (the
# default is about 7% slower there). flodl picks per tensor size by itself.
LIGHT = (128, 512, 1, 50, False)
HEAVY = (256, 2048, 3, 10, True)


def mask_targets(batch, device):
    """The pass on which each row of a mask loop is done: row 0 on pass 16,
    the others spread over passes 4 to 16."""
    return torch.tensor([16 if r == 0 else 4 + (r * 7) % 13 for r in range(batch)],
                        device=device)


class Refine(nn.Module):
    """`layers` residual refinement blocks: x + norm(gelu(linear(x))) each."""

    def __init__(self, dim, layers):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))
            for _ in range(layers))

    def forward(self, x):
        for block in self.blocks:
            x = x + block(x)
        return x


class LoopNet(nn.Module):
    """encoder -> loop(refine) -> decoder, the loop written the way `kind` says."""

    def __init__(self, dim, layers, kind, target=None):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.LayerNorm(dim))
        self.refine = Refine(dim, layers)
        self.decoder = nn.Linear(dim, dim)
        self.kind = kind
        self.target = target
        self.depth = DEPTHS[0]

    def forward(self, x):
        h = self.encoder(x)
        if self.kind == "until":
            # One host read per pass.
            for i in range(BUDGET):
                h = self.refine(h)
                if i + 1 >= UNTIL_PASSES or h.detach().abs().max().item() > 1e30:
                    break
        elif self.kind == "frozen":
            # Every row through the body, the finished ones keeping their state.
            done = None
            for i in range(BUDGET):
                nxt = self.refine(h)
                h = nxt if done is None else torch.where(done.unsqueeze(-1), h, nxt)
                now = self.target <= i + 1
                done = now if done is None else done | now
                if done.all().item():
                    break
        elif self.kind == "compact":
            # The body on the rows not done yet.
            idx = None
            for i in range(BUDGET):
                if idx is None:
                    h = self.refine(h)
                    keep = self.target > i + 1
                    if not keep.all().item():
                        idx = keep.nonzero().squeeze(1)
                else:
                    h = h.index_copy(0, idx, self.refine(h.index_select(0, idx)))
                    idx = idx[self.target.index_select(0, idx) > i + 1]
                if idx is not None and idx.numel() == 0:
                    break
        else:  # depth
            for _ in range(self.depth):
                h = self.refine(h)
        return self.decoder(h)


def _train(name, size, device, model, before_step=None, **kwargs):
    batch, dim, _, batches_per_epoch, fused = size
    batches_per_epoch = kwargs.pop("batches_per_epoch", batches_per_epoch)
    kwargs.pop("batch_size", None)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3,
                                 fused=fused and device.type == "cuda")
    batches = [(torch.randn(batch, dim, device=device), torch.randn(batch, dim, device=device))
               for _ in range(batches_per_epoch)]

    def run_epoch():
        epoch_loss = 0.0
        for i, (x, y) in enumerate(batches):
            if before_step is not None:
                before_step(i)
            loss = F.mse_loss(model(x), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            t = time.perf_counter()
            epoch_loss += loss.item()
            harness._ITEM[0] += time.perf_counter() - t
        return epoch_loss / len(batches)

    return harness.run_epochs(name, run_epoch, list(model.parameters()), device,
                              batches_per_epoch=batches_per_epoch, batch_size=batch, **kwargs)


def _until(name, size, device, **kwargs):
    model = LoopNet(size[1], size[2], "until").to(device)
    return _train(name, size, device, model, **kwargs)


def run_until(device, **kwargs):
    return _until("loop_until", LIGHT, device, **kwargs)


def run_until_heavy(device, **kwargs):
    return _until("loop_until_heavy", HEAVY, device, **kwargs)


def _mask(name, size, device, **kwargs):
    """Both ways PyTorch writes a mask loop, the faster one reported, as the
    flodl side does with its two."""
    best = None
    for arm in ("frozen", "compact"):
        print(f"    arm: {arm}", file=sys.stderr)
        model = LoopNet(size[1], size[2], arm, mask_targets(size[0], device)).to(device)
        result = _train(name, size, device, model, **dict(kwargs))
        result["arm"] = arm
        per_step = result["median_epoch_ms"] / result["batches_per_epoch"]
        print(f"    arm {arm}: {per_step:.3f} ms/step", file=sys.stderr)
        if best is None or result["median_epoch_ms"] < best["median_epoch_ms"]:
            best = result
    print(f"    best: {best['arm']}", file=sys.stderr)
    return best


def run_mask(device, **kwargs):
    return _mask("loop_mask", LIGHT, device, **kwargs)


def run_mask_heavy(device, **kwargs):
    return _mask("loop_mask_heavy", HEAVY, device, **kwargs)


def run_depth(device, **kwargs):
    model = LoopNet(LIGHT[1], LIGHT[2], "depth").to(device)

    def before_step(i):
        model.depth = DEPTHS[i % len(DEPTHS)]

    return _train("loop_depth", LIGHT, device, model, before_step, **kwargs)


VOCAB = 256
D_MODEL = 256
HEADS = 4
SEQ_LEN = 64
PASSES = 6


class Looped(nn.Module):
    """One pre-norm block applied PASSES times, the embedded input re-added
    before each pass, and a readout after each."""

    def __init__(self):
        super().__init__()
        d = D_MODEL
        self.embedding = nn.Embedding(VOCAB, d)
        self.norm1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, HEADS, batch_first=True)
        self.norm2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, VOCAB)

    def forward(self, tokens):
        x0 = self.embedding(tokens)
        h = x0
        readouts = []
        for _ in range(PASSES):
            x = h + x0
            a = self.norm1(x)
            x = x + self.attn(a, a, a, need_weights=False)[0]
            h = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
            readouts.append(self.head(self.norm(h)))
        return readouts


def run_looped_transformer(device, batches_per_epoch=10, batch_size=64, **kwargs):
    model = Looped().to(device)
    # Default and fused Adam time the same on this row.
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = [(torch.randint(0, VOCAB, (batch_size, SEQ_LEN), device=device),
                torch.randint(0, VOCAB, (batch_size * SEQ_LEN,), device=device))
               for _ in range(batches_per_epoch)]

    def run_epoch():
        epoch_loss = 0.0
        for x, y in batches:
            # The loss reads every pass's readout.
            loss = sum(F.cross_entropy(r.reshape(-1, VOCAB), y) for r in model(x))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            t = time.perf_counter()
            epoch_loss += loss.item()
            harness._ITEM[0] += time.perf_counter() - t
        return epoch_loss / len(batches)

    return harness.run_epochs("looped_transformer", run_epoch, list(model.parameters()), device,
                              batches_per_epoch=batches_per_epoch, batch_size=batch_size, **kwargs)
