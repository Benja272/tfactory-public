"""The xp-generic P&L kernel (design §7): ONE formula for the engine and the panel grid.

Every function takes the array module ``xp`` (``numpy`` or ``cupy``) explicitly and
works on arrays with optional leading axes: positions are ``(..., T, P)`` and log
returns ``(..., T)``, so the same code scores one backtest, one asset of a panel, or a
whole chunk of permutation replicates at once. ``Backtester._matrix_backtest_core``
calls it with ``xp=numpy``, so the CPU fallback IS the engine formula (GP2).

All accumulations run in float64 whatever the input dtype (GP3): positions may live as
int8 and are cast to float64 at the multiply.

Only the panel Layer 2 replicate loop chooses the device, through
``select_array_module`` -- the one place this module reads ``gpu_device_available()``,
the only sanctioned probe (GP1). cupy is never imported here; ``cp`` comes from
``src.simulation.gpu_backend`` and is ``None`` on hosts without it.
"""

from dataclasses import dataclass
from types import ModuleType

import numpy as np

from src.simulation.gpu_backend import ArrayLike, cp, gpu_device_available

PARITY_RELATIVE_TOLERANCE = 1e-12
"""GP2: a GPU value ``x_gpu`` agrees with its CPU value ``x`` when
``|x_gpu - x| <= PARITY_RELATIVE_TOLERANCE * max(1, |x|)``. Reductions are not bitwise
across devices (summation order), so this is the contract, pinned by a permanent test."""

POSITION_BYTES = 1
"""Positions live on the device as int8."""

FLOAT64_INTERMEDIATES = 3
"""float64 arrays per position element budgeted by the chunking rule (design §7)."""

DEVICE_MEMORY_SHARE = 0.5
"""Share of the device's free memory one chunk of replicates may claim."""


@dataclass(frozen=True)
class KernelBarReturns:
    """Per-bar kernel output, all float64 and shaped like the positions.

    ``held_positions`` is the Contract A shifted position (bar 0 flat);
    ``previous_held`` is the held position one bar earlier (flat before bar 0);
    ``cost_matrix`` is the transition cost charged on each bar; ``net_returns`` is
    ``held * log_return - cost``.
    """

    held_positions: ArrayLike
    previous_held: ArrayLike
    cost_matrix: ArrayLike
    net_returns: ArrayLike


def _shift_one_bar(xp: ModuleType, matrix: ArrayLike) -> ArrayLike:
    """Shift ``(..., T, P)`` down by one bar along T, filling bar 0 with zeros."""
    return xp.concatenate([xp.zeros_like(matrix[..., :1, :]), matrix[..., :-1, :]], axis=-2)


def net_bar_returns(
    xp: ModuleType, decided_positions: ArrayLike, log_returns: ArrayLike, cost_per_unit: float
) -> KernelBarReturns:
    """Contract A P&L: a position decided at bar t is held from bar t+1; costs are
    charged where the held position changes, ``|held - previous| * cost_per_unit``
    (1x entry/exit, 2x reversal).

    Args:
        xp: ``numpy`` or ``cupy``; every array argument must live on that module.
        decided_positions: ``(..., T, P)`` decided positions, any numeric dtype.
        log_returns: ``(..., T)`` bar log returns aligned to the positions.
        cost_per_unit: slippage plus commission per unit of position change.
    """
    decided = decided_positions.astype(xp.float64)
    returns = log_returns.astype(xp.float64, copy=False)
    held = _shift_one_bar(xp, decided)
    returns_matrix = returns[..., :, None] * held
    previous_held = _shift_one_bar(xp, held)
    cost_matrix = xp.abs(held - previous_held) * cost_per_unit
    return KernelBarReturns(
        held_positions=held,
        previous_held=previous_held,
        cost_matrix=cost_matrix,
        net_returns=returns_matrix - cost_matrix,
    )


def trade_counts(xp: ModuleType, held_positions: ArrayLike) -> ArrayLike:
    """Trade ENTRIES per column, ``(..., P)`` int64: bars where the held position
    changes to a non-flat value (``extract_trades``' ``num_trades``, an open trade at
    the end included)."""
    entries = (held_positions != _shift_one_bar(xp, held_positions)) & (held_positions != 0)
    return xp.sum(entries, axis=-2, dtype=xp.int64)


def reduce_total_return(xp: ModuleType, bar_returns: ArrayLike) -> ArrayLike:
    """The TOTAL_RETURN reducer: the float64 sum of ``(..., T, P)`` bar log returns
    over T, ``(..., P)``. Log returns are additive in time, so the sum IS the total log
    return of each column."""
    return xp.sum(bar_returns.astype(xp.float64, copy=False), axis=-2)


def select_array_module() -> ModuleType:
    """The batched panel dispatch's device choice: ``cupy`` when
    ``gpu_device_available()`` says a usable device exists, else ``numpy``. Called by
    the panel Layer 2 replicate loop only; selection layers (L1, L3) never call it."""
    return cp if gpu_device_available() else np


def to_host(xp: ModuleType, array: ArrayLike) -> np.ndarray:
    """``array`` as a host numpy array (a no-op on numpy)."""
    return array if xp is np else xp.asnumpy(array)


def bytes_per_replicate(n_assets: int, n_bars: int, n_combos: int) -> int:
    """Device bytes budgeted for one replicate: ``N*T*P*(1 + 3*8)`` (int8 positions
    plus three float64 intermediates per position element)."""
    return n_assets * n_bars * n_combos * (POSITION_BYTES + FLOAT64_INTERMEDIATES * 8)


def replicate_chunk_size(n_assets: int, n_bars: int, n_combos: int, free_bytes: int) -> int:
    """Replicates per device chunk: ``floor(0.5 * free_bytes / bytes_per_replicate)``.

    Raises:
        ValueError: if one replicate needs more than half of the free device memory;
            the run is refused rather than left to fail mid-chunk.
    """
    replicate_bytes = bytes_per_replicate(n_assets, n_bars, n_combos)
    chunk = int(DEVICE_MEMORY_SHARE * free_bytes // replicate_bytes)
    if chunk < 1:
        raise ValueError(
            f"One panel replicate needs {replicate_bytes} device bytes ({n_assets} assets x {n_bars} bars x "
            f"{n_combos} combos), more than half of the free device memory ({free_bytes} bytes)."
        )
    return chunk


def device_free_bytes(xp: ModuleType) -> int:
    """Free memory on the current device, read from the device itself.

    Raises:
        ValueError: if ``xp`` is numpy (the host has no device memory to read).
    """
    if xp is np:
        raise ValueError("device_free_bytes needs the device array module, got numpy.")
    free_bytes, _ = xp.cuda.Device().mem_info
    return int(free_bytes)
