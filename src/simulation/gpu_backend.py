"""GPU backend detection for the simulation package.

This module is the SINGLE SOURCE OF TRUTH for GPU (cupy) acceleration. GPU support
is OPTIONAL — cupy is not a hard dependency. On machines without cupy installed (CI,
CPU-only dev boxes) every engine in this package transparently falls back to numpy on
the CPU. To enable GPU acceleration, install cupy manually (e.g. ``pip install
cupy-cuda12x``) on a CUDA-capable machine.

There are two DISTINCT levels of availability — both must hold for a computation to
run on the GPU:

1. ``CUPY_AVAILABLE``        — is the ``cupy`` library importable at all?  (install-time)
2. ``gpu_device_available()`` — is there an actual usable CUDA device present? (runtime)

cupy can be importable on a host that has no GPU, so the runtime probe is what decides
real device usage. On top of that, each engine applies its own ``_should_use_gpu`` size
threshold to decide whether a given workload is large enough to justify the CPU<->GPU
transfer cost. When ``cp`` is ``None`` every GPU branch in the engines is skipped.
"""

from typing import Union

import numpy as np

# cupy is an optional GPU dependency (not in requirements.txt): its absence selects the CPU path.
try:
    import cupy as cp

    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    CUPY_AVAILABLE = False

# Array that may live on CPU (numpy) or GPU (cupy). Collapses to plain np.ndarray when
# cupy is not installed so type hints stay valid on CPU-only environments.
ArrayLike = Union[np.ndarray, cp.ndarray] if CUPY_AVAILABLE else np.ndarray


def gpu_device_available() -> bool:
    """Return True only if cupy is installed AND a usable CUDA device is present.

    cupy can be importable on a machine that has no GPU, so this performs the runtime
    device probe and gives callers a single honest yes/no. Engines call this once at
    construction to set their ``gpu_available`` flag.
    """
    if not CUPY_AVAILABLE:
        return False
    try:
        cp.cuda.Device()
        return True
    except (cp.cuda.runtime.CUDARuntimeError, cp.cuda.driver.CUDADriverError):
        # No usable CUDA device: documented probe result, not a failure.
        return False
