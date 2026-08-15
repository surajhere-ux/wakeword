"""Thread-pool configuration.

Every matrix in this pipeline is small: the mel filterbank multiply is
80x257 @ 257x151. Handing that to a 20-thread BLAS costs far more in
synchronisation than it saves in arithmetic -- measured here, the mel front-end
runs at **2.5 ms on one thread and 16 ms across all of them**, a 6.5x penalty
for using more CPU.

The same applies to the detector, where the goal is to use as little CPU as
possible, and to the dataset build, which is millions of small operations.

This must run before NumPy is imported, because the BLAS reads these variables
when it loads. Entry points call :func:`configure_threads` as their first
statement.
"""

from __future__ import annotations

import os

_VARIABLES = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def configure_threads(threads: int = 1, force: bool = False) -> dict:
    """Limit BLAS/OpenMP thread pools. Returns what was applied.

    Existing values are respected unless ``force`` is set, so an explicit
    ``OMP_NUM_THREADS=8`` in the environment still wins.
    """
    applied = {}
    for name in _VARIABLES:
        if force or name not in os.environ:
            os.environ[name] = str(threads)
        applied[name] = os.environ[name]
    return applied


def torch_threads(threads: int | None = None) -> None:
    """Set PyTorch's own thread count, which is independent of OMP.

    Training on CUDA barely touches CPU threads, but CPU training and ONNX
    export benefit from more than one, so this is set separately from the BLAS
    limit above.
    """
    try:
        import torch
    except ImportError:
        return

    if threads is None:
        threads = 1 if torch.cuda.is_available() else max(1, (os.cpu_count() or 4) // 2)
    torch.set_num_threads(threads)
