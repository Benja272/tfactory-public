"""Typed, seeded null generators for the calibration harness.

Every generator produces log-return-space draws (consistent with the project-wide
log-returns convention) as a ``NullSample``. ``generate(n_obs, n_series, seed)`` is
the single entry point shared by all six generators, so calibration studies can
swap generators without touching call sites.

N1/N2/N6 are exchangeable by construction and license a size *assertion*
(honest-null rule, see ``report_types.is_asserting_generator``). N3/N4/N5 carry
genuine serial or model dependence and only license *characterization*.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np


class NullGeneratorId(Enum):
    """The six registered null generators."""

    N1 = "N1"  # IID Gaussian log returns
    N2 = "N2"  # IID Student-t (df=4) log returns
    N3 = "N3"  # GARCH(1,1)-t log returns
    N4 = "N4"  # AR(1), small rho
    N5 = "N5"  # stationary-block resampled real returns, mean-centered
    N6 = "N6"  # equicorrelated M-strategy panel


@dataclass(frozen=True)
class NullSample:
    """One draw from a null generator.

    ``values`` is always shaped ``(n_obs, n_series)``, even for n_series == 1, so
    every generator shares one contract. ``shared_row_index`` is populated only by
    N6, where cross-strategy dependence must survive a single shared resampled
    time-index vector rather than per-column independent draws.
    """

    generator_id: NullGeneratorId
    seed: int
    values: np.ndarray
    rho: Optional[float] = None
    shared_row_index: Optional[np.ndarray] = None


class NullGenerator(ABC):
    """Base contract every null generator implements."""

    id: NullGeneratorId

    @abstractmethod
    def generate(self, n_obs: int, n_series: int, seed: int) -> NullSample:
        """Draw a null sample of shape (n_obs, n_series), deterministic in seed."""


def _validate_dims(n_obs: int, n_series: int) -> None:
    if n_obs <= 0:
        raise ValueError("n_obs must be positive")
    if n_series <= 0:
        raise ValueError("n_series must be positive")


class N1IIDGaussian(NullGenerator):
    """N1: IID Gaussian log returns, mean 0, configurable sigma."""

    id = NullGeneratorId.N1

    def __init__(self, sigma: float = 0.01):
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self.sigma = sigma

    def generate(self, n_obs: int, n_series: int, seed: int) -> NullSample:
        _validate_dims(n_obs, n_series)
        rng = np.random.default_rng(seed)
        values = rng.normal(0.0, self.sigma, size=(n_obs, n_series))
        return NullSample(generator_id=self.id, seed=seed, values=values)


class N2IIDStudentT(NullGenerator):
    """N2: IID Student-t (df=4) log returns, scaled to the requested sigma."""

    id = NullGeneratorId.N2

    def __init__(self, sigma: float = 0.01, df: int = 4):
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        if df <= 2:
            raise ValueError("df must be > 2 for finite variance")
        self.sigma = sigma
        self.df = df

    def generate(self, n_obs: int, n_series: int, seed: int) -> NullSample:
        _validate_dims(n_obs, n_series)
        rng = np.random.default_rng(seed)
        raw = rng.standard_t(self.df, size=(n_obs, n_series))
        unit_variance_scale = np.sqrt(self.df / (self.df - 2))
        values = (raw / unit_variance_scale) * self.sigma
        return NullSample(generator_id=self.id, seed=seed, values=values)


_GARCH_BURN_IN = 500  # steps discarded so recorded observations start from the
# stationary distribution rather than the unconditional-variance point start.


class N3GarchT(NullGenerator):
    """N3: GARCH(1,1) with Student-t innovations. Model-dependent — never asserted.

    ``generate`` runs ``_GARCH_BURN_IN`` extra steps before the requested
    ``n_obs`` and discards them, so the returned series is drawn from the
    process's stationary distribution rather than starting exactly at the
    unconditional variance (characterize-only hygiene; does not change N3's
    never-asserted status).
    """

    id = NullGeneratorId.N3

    def __init__(
        self,
        omega: float = 1e-6,
        alpha_arch: float = 0.05,
        beta_garch: float = 0.90,
        df: int = 5,
    ):
        if alpha_arch < 0 or beta_garch < 0:
            raise ValueError("alpha_arch and beta_garch must be non-negative")
        if alpha_arch + beta_garch >= 1.0:
            raise ValueError("alpha_arch + beta_garch must be < 1 for a stationary process")
        if df <= 2:
            raise ValueError("df must be > 2 for finite variance")
        self.omega = omega
        self.alpha_arch = alpha_arch
        self.beta_garch = beta_garch
        self.df = df

    def generate(self, n_obs: int, n_series: int, seed: int) -> NullSample:
        _validate_dims(n_obs, n_series)
        rng = np.random.default_rng(seed)
        t_unit_scale = np.sqrt(self.df / (self.df - 2))
        unconditional_var = self.omega / (1.0 - self.alpha_arch - self.beta_garch)

        total_steps = n_obs + _GARCH_BURN_IN
        values = np.empty((n_obs, n_series))
        for s in range(n_series):
            sigma2 = unconditional_var
            prev_eps2 = unconditional_var
            innovations = rng.standard_t(self.df, size=total_steps) / t_unit_scale
            eps = np.empty(total_steps)
            for t in range(total_steps):
                sigma2 = self.omega + self.alpha_arch * prev_eps2 + self.beta_garch * sigma2
                eps[t] = innovations[t] * np.sqrt(sigma2)
                prev_eps2 = eps[t] ** 2
            values[:, s] = eps[_GARCH_BURN_IN:]
        return NullSample(generator_id=self.id, seed=seed, values=values)


class N4AR1(NullGenerator):
    """N4: AR(1) with small rho. Serially dependent — never asserted."""

    id = NullGeneratorId.N4

    def __init__(self, rho: float = 0.05, sigma: float = 0.01):
        if not (-1.0 < rho < 1.0):
            raise ValueError("rho must be in (-1, 1)")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self.rho = rho
        self.sigma = sigma

    def generate(self, n_obs: int, n_series: int, seed: int) -> NullSample:
        _validate_dims(n_obs, n_series)
        rng = np.random.default_rng(seed)
        innovation_sigma = self.sigma * np.sqrt(1.0 - self.rho**2)
        innovations = rng.normal(0.0, innovation_sigma, size=(n_obs, n_series))
        values = np.empty_like(innovations)
        values[0, :] = rng.normal(0.0, self.sigma, size=n_series)
        for t in range(1, n_obs):
            values[t, :] = self.rho * values[t - 1, :] + innovations[t, :]
        return NullSample(generator_id=self.id, seed=seed, values=values, rho=self.rho)


class N5StationaryBlockReal(NullGenerator):
    """N5: stationary-block resampled real returns, mean-centered. Never asserted."""

    id = NullGeneratorId.N5

    def __init__(self, real_returns: np.ndarray, mean_block_length: float = 10.0):
        real_returns = np.asarray(real_returns, dtype=float)
        if real_returns.ndim != 1 or len(real_returns) < 2:
            raise ValueError("real_returns must be a 1-D array with at least 2 observations")
        if mean_block_length <= 0:
            raise ValueError("mean_block_length must be positive")
        self.centered = real_returns - real_returns.mean()
        self.mean_block_length = mean_block_length

    def generate(self, n_obs: int, n_series: int, seed: int) -> NullSample:
        _validate_dims(n_obs, n_series)
        rng = np.random.default_rng(seed)
        n_real = len(self.centered)
        restart_prob = 1.0 / self.mean_block_length

        values = np.empty((n_obs, n_series))
        for s in range(n_series):
            out = np.empty(n_obs)
            idx = int(rng.integers(0, n_real))
            out[0] = self.centered[idx]
            for t in range(1, n_obs):
                if rng.random() < restart_prob:
                    idx = int(rng.integers(0, n_real))
                else:
                    idx = (idx + 1) % n_real
                out[t] = self.centered[idx]
            values[:, s] = out
        return NullSample(generator_id=self.id, seed=seed, values=values)


class N6EquicorrelatedPanel(NullGenerator):
    """N6: equicorrelated M-strategy panel via one shared common factor.

    Every column is ``sqrt(rho) * common + sqrt(1-rho) * idiosyncratic``, so the
    panel's true pairwise correlation is exactly ``rho``. The common factor and the
    idiosyncratic block are both drawn once and then re-indexed through ONE shared
    resampled row-index vector, so cross-strategy dependence survives resampling
    (Requirement "Null generators N1-N6", scenario "N6 preserves cross-strategy
    correlation").
    """

    id = NullGeneratorId.N6

    def __init__(self, rho: float = 0.5, sigma: float = 0.01):
        if not (-1.0 <= rho < 1.0):
            raise ValueError("rho must be in [-1, 1)")
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self.rho = rho
        self.sigma = sigma

    def generate(self, n_obs: int, n_series: int, seed: int) -> NullSample:
        _validate_dims(n_obs, n_series)
        rng = np.random.default_rng(seed)

        base_common = rng.normal(0.0, 1.0, size=n_obs)
        base_idio = rng.normal(0.0, 1.0, size=(n_obs, n_series))
        shared_row_index = rng.permutation(n_obs)

        common = base_common[shared_row_index]
        idio = base_idio[shared_row_index, :]

        factor_loading = np.sqrt(self.rho)
        idio_loading = np.sqrt(1.0 - self.rho)
        values = self.sigma * (factor_loading * common[:, None] + idio_loading * idio)
        return NullSample(
            generator_id=self.id,
            seed=seed,
            values=values,
            rho=self.rho,
            shared_row_index=shared_row_index,
        )


def n6_asset_panel(rho: float, n_assets: int, n_obs: int, seed: int, sigma: float = 0.01) -> NullSample:
    """N6 asset-panel entry point (SC12): identical construction to
    `N6EquicorrelatedPanel`, relabeled for cross-ASSET correlation (portfolio
    permutation calibration) rather than N6's original cross-STRATEGY
    semantics. Consumed by `N6PanelOHLCAdapter` to measure `PermutationScheme`
    size through the real permutation machinery.
    """
    return N6EquicorrelatedPanel(rho=rho, sigma=sigma).generate(n_obs=n_obs, n_series=n_assets, seed=seed)
