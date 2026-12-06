"""End-to-end rows: one epoch of CIFAR-10 through ResNet-20, with the data
pipeline inside the timed step. Mirrors benchmarks/src/pipeline.rs.

- cifar_static: the reference. The same augmented batches every epoch,
  already on the device.
- cifar_resident: the whole dataset as one tensor on the device, shuffled
  by a random permutation and augmented there with hand-written tensor
  code. What flodl's default loader does, written out.
- cifar_streaming: what the PyTorch documentation teaches. A Dataset whose
  __getitem__ goes through PIL and torchvision transforms, a DataLoader
  with worker processes, pinned memory and a non-blocking transfer. Run
  in the main process (the DataLoader default) and with 4, 8 and 16
  workers; the fastest is reported, and every count is printed.

Batch 128, random crop with 4 pixels of padding and random horizontal
flip, each drawn per sample, on every row.
"""

import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

BATCH = 128
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
WORKER_COUNTS = (4, 8, 16)


def data_dir():
    env = os.environ.get("FLODL_BENCH_CIFAR")
    return Path(env) if env else Path(__file__).resolve().parents[3] / "ddp-bench/data/cifar10"


def load():
    """(images uint8 [N, 3, 32, 32], labels int64 [N]) from the binary files."""
    records = []
    for k in range(1, 6):
        path = data_dir() / f"data_batch_{k}.bin"
        if not path.exists():
            raise FileNotFoundError(
                f"CIFAR-10 not found at {data_dir()}. Stage it with any "
                "`fdl ddp-bench --model resnet` run, or set FLODL_BENCH_CIFAR.")
        records.append(np.fromfile(path, dtype=np.uint8).reshape(-1, 3073))
    raw = np.concatenate(records)
    return raw[:, 1:].reshape(-1, 3, 32, 32), raw[:, 0].astype(np.int64)


def augment(images, device):
    """images: float [B, 3, 32, 32] in [0, 1] on the device. Normalize, pad
    by 4, one random crop and one coin-flip mirror per sample: two gathers,
    row indices then column indices, reversed where mirrored."""
    b = images.shape[0]
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    padded = F.pad((images - mean) / std, (4, 4, 4, 4))
    dy = torch.randint(0, 9, (b, 1), device=device)
    dx = torch.randint(0, 9, (b, 1), device=device)
    mirrored = torch.rand(b, 1, device=device) < 0.5
    j = torch.arange(32, device=device).view(1, 32)
    iy = (dy + j).view(b, 1, 32, 1).expand(b, 3, 32, 40)
    ix = (dx + torch.where(mirrored, 31 - j, j)).view(b, 1, 1, 32).expand(b, 3, 32, 32)
    return padded.gather(2, iy).gather(3, ix)


def light():
    """A model the GPU finishes in well under a millisecond: two strided
    convolutions and a linear layer."""
    import torch.nn as nn
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10))


def _setup(device, light_model=False):
    from tier1.resnet20 import ResNet20
    model = (light() if light_model else ResNet20()).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=1e-4)
    model.train()
    return model, optimizer


def _step(model, optimizer, x, y):
    import harness
    loss = F.cross_entropy(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    t = time.perf_counter()
    value = loss.item()
    harness._ITEM[0] += time.perf_counter() - t
    return value


def _run(name, run_epoch, model, device, steps, **kwargs):
    from harness import run_epochs
    kwargs.setdefault("warmup_epochs", 1)
    kwargs.setdefault("measured_epochs", 5)
    return run_epochs(name, run_epoch, list(model.parameters()), device,
                      batches_per_epoch=steps, batch_size=BATCH, **kwargs)


def run_static(device, light_model=False, **kwargs):
    images, labels = load()
    images = torch.from_numpy(images).to(device).float().div_(255)
    labels = torch.from_numpy(labels).to(device)
    steps = len(labels) // BATCH
    batches = [(augment(images[k * BATCH:(k + 1) * BATCH], device), labels[k * BATCH:(k + 1) * BATCH])
               for k in range(steps)]
    model, optimizer = _setup(device, light_model)

    def run_epoch():
        return sum(_step(model, optimizer, x, y) for x, y in batches) / steps

    return _run(_name("static", True, light_model), run_epoch, model, device, steps, **kwargs)


def _name(kind, train, light_model):
    if not train:
        return f"loader_{kind}"
    return f"cifar_light_{kind}" if light_model else f"cifar_{kind}"


def run_resident(device, train=True, light_model=False, **kwargs):
    images, labels = load()
    images = torch.from_numpy(images).to(device).float().div_(255)
    labels = torch.from_numpy(labels).to(device)
    steps = len(labels) // BATCH
    model, optimizer = _setup(device, light_model)

    def run_epoch():
        order = torch.randperm(len(labels), device=device)
        total = 0.0
        for k in range(steps):
            idx = order[k * BATCH:(k + 1) * BATCH]
            x = augment(images[idx], device)
            total += _step(model, optimizer, x, labels[idx]) if train else x.sum().item()
        return total / steps

    return _run(_name("resident", train, light_model), run_epoch, model, device, steps, **kwargs)


class CifarDataset(torch.utils.data.Dataset):
    """Per-sample access as torchvision.datasets.CIFAR10 does it: the image
    array becomes a PIL image, and the transform runs on that."""

    def __init__(self, images, labels, transform):
        self.images = np.ascontiguousarray(images.transpose(0, 2, 3, 1))  # HWC
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        from PIL import Image
        return self.transform(Image.fromarray(self.images[i])), int(self.labels[i])


def run_streaming(device, train=True, light_model=False, **kwargs):
    from torchvision import transforms
    images, labels = load()
    dataset = CifarDataset(images, labels, transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ]))
    steps = len(labels) // BATCH
    best = None
    name = _name("streaming", train, light_model)
    # 0 is the DataLoader default: loading in the main process. The loader
    # alone also runs with 1 and 2 workers, to show how the rate grows.
    for workers in ((0,) + WORKER_COUNTS if train else (0, 1, 2) + WORKER_COUNTS):
        print(f"    workers: {workers}", file=sys.stderr)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=BATCH, shuffle=True, drop_last=True,
            num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
        model, optimizer = _setup(device, light_model)

        def run_epoch():
            total = 0.0
            for x, y in loader:
                x = x.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                total += _step(model, optimizer, x, y) if train else x.sum().item()
            return total / steps

        result = _run(name, run_epoch, model, device, steps, **kwargs)
        result["workers"] = workers
        per_step = result["median_epoch_ms"] / steps
        print(f"    workers {workers}: {per_step:.3f} ms/batch, {BATCH / per_step * 1000:,.0f} images/s",
              file=sys.stderr)
        if best is None or result["median_epoch_ms"] < best["median_epoch_ms"]:
            best = result
        del loader
    print(f"    best: {best['workers']} workers", file=sys.stderr)
    return best
