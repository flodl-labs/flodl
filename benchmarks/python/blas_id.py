"""Report which cuBLAS a benchmark side runs on.

GEMM lives in libcublasLt, and two builds of it can differ by tens of percent
on one model, so a comparison only means something when both sides load the
same one. The library is identified from the process that loaded it, never
from what is installed: an inherited LD_LIBRARY_PATH outranks a wheel's
RUNPATH and silently substitutes another build.

  blas_id.py --pytorch     the libcublasLt this PyTorch loads
  blas_id.py PATH...       the libcublasLt among PATHs (flodl-bench --loaded-blas)

Prints `<version> <path>`, or nothing when no libcublasLt is involved.
"""

import ctypes
import sys


def version(path):
    lib = ctypes.CDLL(path)
    parts = []
    for prop in range(3):  # major, minor, patch
        value = ctypes.c_int()
        if lib.cublasLtGetProperty(prop, ctypes.byref(value)) != 0:
            return "unknown"
        parts.append(str(value.value))
    return ".".join(parts)


def loaded_by_pytorch():
    import torch

    if not torch.cuda.is_available():
        return []
    x = torch.randn(8, 8, device="cuda")
    (x @ x).sum().item()
    with open("/proc/self/maps") as maps:
        return sorted({line.split()[-1] for line in maps if "libcublasLt" in line})


def main():
    args = sys.argv[1:]
    paths = loaded_by_pytorch() if args == ["--pytorch"] else args
    for path in paths:
        if "libcublasLt" in path:
            print(version(path), path)
            return


if __name__ == "__main__":
    main()
