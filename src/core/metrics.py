"""
Metrics and Performance Calculation Module

This module contains functions for calculating various performance metrics
used in algorithmic trading and backtesting.
"""

from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import norm

# Import result objects for type safety
from src.core.position_sizing import (
    compute_account_hprs,
    compute_joint_hpr,
    create_empirical_distribution,
    generate_scenario_combinations,
    simulate_aggregate_equity,
    vince_drawdown_risk,
)
from src.core.result_types.metrics_results import (
    DeflatedSharpeResult,
    LSMMetricsResult,
    MinBtlResult,
    ParticipationRatioResult,
    PortfolioLSMMetricsResult,
)
from src.core.result_types.position_sizing_results import ScenarioCombination
from src.preprocessing import MetricType

# Note: position_sizing imports moved inside functions to avoid circular imports

# Euler-Mascheroni constant, used by expected_max_std_normal (D9, Pseudo-Mathematics
# preprint Prop 2.1 Eq 2.4).
EULER_MASCHERONI_GAMMA = 0.5772156649015329


def compute_hpr(log_returns_array: np.ndarray, f: float, largest_log_loss: float) -> np.ndarray:
    """
    Compute Ralph Vince's Holding Period Return (HPR) for each trade.

    Input convention (shared by every Vince HPR helper in ``metrics`` and ``position_sizing``):
    trades and the largest loss are passed in LOG space, as everywhere else in the library, and
    are converted to SIMPLE returns before the book formula is applied. Vince (*The Mathematics
    of Money Management*, 1992) defines ``HPR = 1 + f * (-trade / biggest_loss)`` on ARITHMETIC
    P&L, so the linear formula is kept and only its inputs are made arithmetic.

    Args:
        log_returns_array: Array of trade log returns
        f: Fraction of capital risked (0 < f <= 1)
        largest_log_loss: Largest single-trade loss as a positive LOG magnitude (``-min(log_r)``)

    Returns:
        Array of HPR values

    Formula:
        s_i = exp(log_return_i) - 1
        L = 1 - exp(-largest_log_loss)        (= -min(s), the biggest simple loss)
        HPR_i(f) = 1 + f * (s_i / L)

        f = 1 is the book's full fraction: the biggest loss has HPR 0 (ruin), which raises. The
        unsized trade (HPR_i = 1 + s_i) is f = L, not f = 1.

    Example:
        - log returns ln(1.10), ln(0.95), ln(1.02) -> simple 0.10, -0.05, 0.02
        - largest_log_loss = -ln(0.95) -> L = 0.05
        - f = 0.5 -> HPR = [2.0, 0.5, 1.2]
    """
    if largest_log_loss <= 0:
        raise ValueError("largest_log_loss must be positive")
    if f <= 0 or f > 1:
        raise ValueError("f must be between 0 and 1 (where f=1 means 100% capital)")

    simple_returns = np.expm1(log_returns_array)
    largest_simple_loss = -np.expm1(-largest_log_loss)
    hpr = 1.0 + f * (simple_returns / largest_simple_loss)
    # Check for negative HPR values (capital goes to zero or negative)
    if np.any(hpr <= 0):
        raise ValueError("HPR values must be positive. Reduce f or check log returns data.")

    return hpr


def geometric_mean(returns: Union[pd.Series, ArrayLike]) -> float:
    """
    Calculate geometric mean return (EGM - Expected Geometric Mean)

    Args:
        returns: Series or array of returns

    Returns:
        Geometric mean of returns

    Formula:
        EGM(f) = [∏(i=1 to n) HPR_i(f)]^(1/n)
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)

    if len(returns_array) == 0:
        return 0.0

    # Handle negative values
    if np.any(returns_array <= 0):
        # Convert to HPR format if these are simple returns
        hpr_values = 1.0 + returns_array
        if np.any(hpr_values <= 0):
            return -np.inf  # Invalid geometric mean
        return float(np.prod(hpr_values) ** (1.0 / len(hpr_values)) - 1.0)

    # If these are already HPR values
    return float(np.prod(returns_array) ** (1.0 / len(returns_array)))


def compute_ghpr(log_returns_array: np.ndarray, f: float, largest_log_loss: float) -> float:
    """
    Compute traditional Geometric Holding Period Return (GHPR) of the book HPRs (see compute_hpr)

    Args:
        log_returns_array: Array of trade log returns
        f: Fraction of capital risked (where f=1 means 100% capital)
        largest_log_loss: Largest single-trade loss as a positive log magnitude

    Returns:
        GHPR value (equal weighting)

    Formula:
        GHPR(f) = [∏(i=1 to n) HPR_i(f)]^(1/n)
    """
    hpr_array = compute_hpr(log_returns_array, f, largest_log_loss)
    return float(np.prod(hpr_array) ** (1.0 / len(hpr_array)))


def compute_weighted_ghpr(
    scenario_combinations: List[ScenarioCombination], f_vector: np.ndarray, largest_log_loss_vector: np.ndarray
) -> float:
    """
    Enhanced GHPR using empirical probabilities with log returns:
    GHPR(f₁, .., fₙ) = ∏ₖ₌₁ⁿ HPR(f₁, .., fₙ)ₖ^probₖ

    Args:
        scenario_combinations: List of ScenarioCombination objects with joint probabilities
        f_vector: Position size fractions for each system (where f=1 means 100% capital)
        largest_log_loss_vector: Largest loss of each system as a positive log magnitude

    Returns:
        Weighted GHPR value

    Where:
    - Each HPR is raised to the power of its empirical probability P_i
    - probₖ = ∏ᵢ P_i (joint probability from K-means clustering)
    - P_i = (trades in cluster i) / (total trades)
    - scenario_values are log returns, converted to simple returns by compute_joint_hpr (book HPR)

    This replaces equal weighting with realistic empirical weighting
    """
    ghpr = 1.0

    for combo in scenario_combinations:
        # Book HPR of this joint scenario (log inputs converted to simple inside)
        hpr = compute_joint_hpr(f_vector, combo.scenario_values, largest_log_loss_vector)

        # Each HPR raised to the power of its empirical probability
        if hpr > 0:
            ghpr *= hpr**combo.joint_probability
        else:
            return 0.0  # Ruin scenario

    return ghpr


def time_weighted_return(log_returns_array: np.ndarray, f: float, largest_log_loss: float) -> float:
    """
    Compute Time-Weighted Return (TWR) of the book HPRs (see compute_hpr)

    Args:
        log_returns_array: Array of trade log returns
        f: Fraction of capital risked (where f=1 means 100% capital)
        largest_log_loss: Largest single-trade loss as a positive log magnitude

    Returns:
        TWR value

    Formula:
        TWR(f) = ∏(i=1 to n) HPR_i(f)
    """
    hpr_array = compute_hpr(log_returns_array, f, largest_log_loss)
    return float(np.prod(hpr_array))


def log_drawdown_path(log_returns_array: np.ndarray) -> np.ndarray:
    """
    Per-bar drawdown in log space: running max of the cumulative log return minus it.

    Reference point: the FIRST OBSERVED BAR, not the starting equity. The first bar's
    cumulative return seeds the running max, so a loss on the first bar is not a
    drawdown (``[-0.1, 0.05, 0.02]`` -> ``[0, 0, 0]``). Prepend a zero return to measure
    from the starting equity instead.

    Units: LOG drawdown (``max_log_peak - cum_log``); convert with ``1 - exp(-dd)``.

    Shared by every historical drawdown in the library, each choosing its own convention:
        - ``max_drawdown`` (historical): prepends 0 -> starting equity, simple fraction.
        - ``calculate_max_drawdown_from_returns`` (log, historical): as-is -> first
          observed bar, log units.
        - ``position_sizing_layer._max_drawdown_and_tuw``: as-is -> first observed bar,
          simple fraction.

    Args:
        log_returns_array: Per-bar log returns

    Returns:
        Non-negative log drawdown per bar (same length as the input)
    """
    cumulative_returns = np.cumsum(log_returns_array)
    return np.maximum.accumulate(cumulative_returns) - cumulative_returns


def max_drawdown(
    log_returns_array: np.ndarray,
    use_permutations: bool = True,
    confidence: float = 0.95,
    error: Optional[float] = None,
    periods_per_year: Optional[int] = None,
    horizon_bars: Optional[int] = None,
    ruin_threshold: float = 0.5,
    random_state: Optional[int] = None,
) -> float:
    """
    Maximum drawdown of a log-return series, as a SIMPLE fraction (0 to 1).

    Convention (deliberately different from ``calculate_max_drawdown_from_returns`` and
    ``position_sizing_layer._max_drawdown_and_tuw``; the owner keeps them separate):
        - Historical (``use_permutations=False``): reference point is the STARTING
          EQUITY (a zero return is prepended), so a first-bar loss IS a drawdown.
          Returns ``1 - exp(-max_log_dd)``. ``[-0.1, 0.05, 0.02]`` -> 0.0952 (= 1 - e^-0.1);
          ``[0.1, -0.05, 0.02]`` -> 0.0488 (= 1 - e^-0.05).
        - Permutation (``use_permutations=True``): the ``confidence`` quantile of
          ``vince_drawdown_risk``'s simulated per-path max drawdown, also anchored at the
          starting equity and a simple fraction. A length-1 input short-circuits to 0.0
          (``[-0.2]`` -> 0.0), unlike ``calculate_max_drawdown_from_returns``.

    Callers: ``compute_lsm_metrics`` and ``compute_portfolio_lsm_metrics`` (RoMaD
    denominator, permutation branch); ``PositionSizingLayer`` single-asset path
    (``realized_max_dd``, historical branch, compared with Vince's anchored per-path
    distribution).

    Args:
        log_returns_array: Per-bar (or per-trade) log returns
        use_permutations: If True, use Monte Carlo permutations; if False, use historical max
        confidence: Confidence level for permutation-based max drawdown (percentile)
        error: Error margin for Monte Carlo simulation. Omitted resolves to the
            adaptive rank-error default (see vince_drawdown_risk._resolve_rank_error).
        periods_per_year: F7-c: bars per year, required together with horizon_bars
            (or omit both). max_dd never reads the CAGR horizon itself, but every
            call still reaches vince_drawdown_risk, so a partial (bars, no rate) or
            (rate, no bars) spec is still rejected there.
        horizon_bars: F7-c: number of bars the calibration window spans. See
            periods_per_year; pass both or neither.
        ruin_threshold: Ruin threshold for vince_drawdown_risk (not used for max drawdown)
        random_state: Seed of the permutation paths (None leaves them unseeded). With the same
            seed and sizing as ``find_optimal_f`` the value equals its ``constraint_value``.

    Returns:
        Maximum drawdown as a fraction (0 to 1)

    Formula:
        - Historical: MaxDD = max_t[1 - Equity(t) / max(s≤t) Equity(s)]
        - Permutation: MaxDD = percentile(permuted_drawdowns, confidence)
    """
    if len(log_returns_array) == 0:
        return 0.0

    if not use_permutations:
        # Historical calculation in log space, anchored at the initial equity log(1) = 0
        drawdown_log = log_drawdown_path(np.concatenate([[0.0], log_returns_array]))
        max_drawdown_pct = 1.0 - np.exp(-np.max(drawdown_log))  # Convert back to percentage
        return float(max_drawdown_pct)

    # Monte Carlo permutation-based calculation
    # Convert equity curve to returns for vince_drawdown_risk
    if len(log_returns_array) < 2:
        return 0.0

    # Calculate returns from equity curve

    # Use vince_drawdown_risk to get permutation-based drawdown distribution
    [vince_result] = vince_drawdown_risk(
        log_returns_array=[log_returns_array],
        confidence=confidence,
        error=error,
        horizon_bars=horizon_bars,
        periods_per_year=periods_per_year,
        initial_capital=1.0,
        is_log_returns=True,  # Log returns, not P&L
        ruin_threshold=ruin_threshold,
        random_state=random_state,
    )

    # Return the confidence percentile of drawdown distribution
    # This gives us the "worst-case" drawdown at the specified confidence level
    return float(vince_result.max_dd)  # Access as attribute, not dict key


def romad(egm_value: float, max_dd_value: float) -> float:
    """
    Calculate Return over Maximum Drawdown (RoMaD)

    Args:
        egm_value: Expected Geometric Mean return
        max_dd_value: Maximum drawdown value

    Returns:
        RoMaD ratio

    Raises:
        ValueError: When max_dd_value is zero but egm_value is non-zero

    Formula:
        RoMaD(f) = EGM(f) / MaxDD(f)
    """
    if not np.isfinite(egm_value):
        raise ValueError(f"EGM value must be finite, got: {egm_value}")

    if max_dd_value == 0:
        if egm_value == 0:
            return 0.0  # No return, no drawdown
        else:
            raise ValueError(f"Cannot calculate RoMaD: max drawdown is zero but EGM is {egm_value}")

    if max_dd_value < 0:
        raise ValueError(f"Maximum drawdown must be non-negative, got: {max_dd_value}")

    result = egm_value / max_dd_value

    if not np.isfinite(result):
        raise ValueError(f"RoMaD calculation resulted in non-finite value: {result}")

    return float(result)


def profit_factor(pl_array: np.ndarray) -> float:
    """
    Calculate Profit Factor

    Args:
        pl_array: Array of trade P/L values

    Returns:
        Profit factor

    Formula:
        ProfitFactor = sum(winning trades) / sum(|losing trades|)
    """
    winning_trades = pl_array[pl_array > 0]
    losing_trades = pl_array[pl_array < 0]

    if len(losing_trades) == 0:
        return np.inf if len(winning_trades) > 0 else 1.0

    total_wins = float(np.sum(winning_trades))
    total_losses = float(np.sum(np.abs(losing_trades)))

    return total_wins / total_losses if total_losses > 0 else np.inf


def sharpe_ratio(
    returns: Union[pd.Series, ArrayLike],
    risk_free_rate: float = 0.0,
    annualize: bool = True,
    periods_per_year: int = 252,
) -> float:
    """
    Calculate Sharpe ratio, annualized by default.

    Args:
        returns: Series or array of per-trade log returns
        risk_free_rate: Risk-free rate expressed per-period (same frequency as returns).
            Default 0.0. Note: this is NOT an annual rate — pass the per-period equivalent.
        annualize: If True (default), multiply by sqrt(periods_per_year) to produce an
            annualized Sharpe. Set to False to obtain the raw per-trade ratio for
            diagnostic purposes; do NOT use the non-annualized value to compare
            strategies run at different data frequencies.
        periods_per_year: Trading periods per calendar year used for annualization.
            Default 252 (equity trading-day convention). Pass 365 for crypto/FX daily data.

    Returns:
        Annualized Sharpe ratio (or per-trade ratio when annualize=False).

    Formula:
        Sharpe = (mean_return - risk_free_rate) / std_return * sqrt(periods_per_year)
        (std uses ddof=1; guards: < 2 points -> 0.0, std == 0 -> 0.0)
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)

    if len(returns_array) == 0:
        return 0.0

    # Need at least 2 data points to calculate standard deviation with ddof=1
    if len(returns_array) < 2:
        return 0.0

    mean_return = float(np.mean(returns_array))
    std_return = float(np.std(returns_array, ddof=1))

    if std_return == 0:
        return 0.0

    per_period = (mean_return - risk_free_rate) / std_return
    if annualize:
        return per_period * float(np.sqrt(periods_per_year))
    return per_period


def skewness(returns: Union[pd.Series, ArrayLike]) -> float:
    """
    Calculate sample skewness (population/biased third standardized moment).

    Args:
        returns: Series or array of per-period returns

    Returns:
        Skewness (0.0 for a symmetric distribution; requires >= 2 points)

    Formula:
        skew = mean((x - mean(x))^3) / mean((x - mean(x))^2)^1.5
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns, dtype=float)
    if len(returns_array) < 2:
        return 0.0

    mean = float(np.mean(returns_array))
    m2 = float(np.mean((returns_array - mean) ** 2))
    if m2 == 0:
        return 0.0

    m3 = float(np.mean((returns_array - mean) ** 3))
    return m3 / m2**1.5


def kurtosis_raw(returns: Union[pd.Series, ArrayLike]) -> float:
    """
    Calculate RAW (Pearson) sample kurtosis (population/biased fourth standardized
    moment; normal distribution = 3.0). This is NOT excess kurtosis (normal = 0.0).

    Passing excess kurtosis into probabilistic_sharpe_ratio/deflated_sharpe_ratio
    silently biases PSR/DSR -- this is the exact defect that disqualified
    quantstats, quantstats-lumi and vectorbt as PSR/DSR oracles (D9).

    Args:
        returns: Series or array of per-period returns

    Returns:
        Raw kurtosis (3.0 -- the normal value -- for a degenerate <2-point or
        zero-variance sample, never 0.0, since raw kurtosis is never 0 for any
        real distribution)

    Formula:
        kurtosis_raw = mean((x - mean(x))^4) / mean((x - mean(x))^2)^2
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns, dtype=float)
    if len(returns_array) < 2:
        return 3.0

    mean = float(np.mean(returns_array))
    m2 = float(np.mean((returns_array - mean) ** 2))
    if m2 == 0:
        return 3.0

    m4 = float(np.mean((returns_array - mean) ** 4))
    return m4 / m2**2


def expected_max_std_normal(n: int) -> float:
    """
    Expected maximum of N i.i.d. standard normal draws (Gumbel-MDA approximation).

    Shared primitive (D9, Pseudo-Mathematics preprint Prop 2.1 Eq 2.4). Two
    consumers: deflated_sharpe_ratio (SR0 = sqrt(V[SR_hat]) * E_N) and
    minimum_backtest_length (MinBTL = (E_N / SR_target)^2) -- E_N is SR0 at V = 1,
    which is why one primitive serves both.

    Args:
        n: Number of i.i.d. trials (must be > 1)

    Returns:
        E_N, the expected maximum of N standard normal draws

    Raises:
        ValueError: If n <= 1 (Phi^-1(0) is undefined)

    Formula:
        E_N = (1 - gamma) * Phi^-1(1 - 1/N) + gamma * Phi^-1(1 - 1/(N*e))
        gamma = Euler-Mascheroni constant (~0.5772156649)
    """
    if n <= 1:
        raise ValueError(f"n must be > 1 to define the expected maximum, got {n}")

    quantile_1 = float(norm.ppf(1.0 - 1.0 / n))
    quantile_2 = float(norm.ppf(1.0 - 1.0 / (n * np.e)))
    return (1.0 - EULER_MASCHERONI_GAMMA) * quantile_1 + EULER_MASCHERONI_GAMMA * quantile_2


def sharpe_variance_factor(sr_hat: float, skew: float, kurtosis_raw_value: float) -> float:
    """
    Variance factor shared by probabilistic_sharpe_ratio and deflated_sharpe_ratio's
    default (in-sample) variance term (Bailey & Lopez de Prado 2014, Eq 2).

    Args:
        sr_hat: Non-annualized (per-period) sample Sharpe ratio
        skew: Sample skewness (gamma3)
        kurtosis_raw_value: RAW (Pearson) sample kurtosis (gamma4, normal = 3)

    Returns:
        1 - skew * sr_hat + (kurtosis_raw_value - 1) / 4 * sr_hat^2

    Formula reference:
        vc = 1 - gamma3 * SR_hat + ((gamma4 - 1) / 4) * SR_hat^2
    """
    return 1.0 - skew * sr_hat + (kurtosis_raw_value - 1.0) / 4.0 * sr_hat**2


def probabilistic_sharpe_ratio(
    sr_hat: float,
    sr_benchmark: float,
    skew: float,
    kurtosis_raw_value: float,
    n_periods: int,
) -> float:
    """
    Probabilistic Sharpe Ratio (Bailey & Lopez de Prado 2014): the probability that
    the true Sharpe ratio exceeds sr_benchmark, given the observed sample.

    Args:
        sr_hat: Non-annualized (per-period) sample Sharpe ratio (ddof=1)
        sr_benchmark: Benchmark Sharpe ratio (SR*). Pass sr0 (from
            deflated_sharpe_ratio's expected_max_std_normal scaling) to get DSR.
        skew: Sample skewness (gamma3)
        kurtosis_raw_value: RAW (Pearson) sample kurtosis (gamma4, normal = 3) --
            NEVER excess kurtosis
        n_periods: Number of return observations (T) used to estimate sr_hat

    Returns:
        PSR(sr_benchmark), a probability in [0, 1]

    Raises:
        ValueError: If n_periods < 2, or if the variance factor is <= 0 (the
            moments/Sharpe combination makes the variance of the estimator
            undefined -- never clamped to a fabricated value)

    Formula:
        PSR(SR*) = Phi[(SR_hat - SR*) * sqrt(T-1) / sqrt(vc)]
        vc = sharpe_variance_factor(SR_hat, gamma3, gamma4)
    """
    if n_periods < 2:
        raise ValueError(f"n_periods must be >= 2, got {n_periods}")

    variance_component = sharpe_variance_factor(sr_hat, skew, kurtosis_raw_value)
    if variance_component <= 0:
        raise ValueError(
            f"variance factor {variance_component:.6g} <= 0 -- PSR is undefined for this "
            "moments/Sharpe combination (never clamped to a fabricated value)"
        )

    std_sr = np.sqrt(variance_component / (n_periods - 1))
    z_score = (sr_hat - sr_benchmark) / std_sr
    return float(norm.cdf(z_score))


def deflated_sharpe_ratio(
    sr_hat: float,
    skew: float,
    kurtosis_raw_value: float,
    n_periods: int,
    n_trials: int,
    sr_variance: Optional[float] = None,
) -> DeflatedSharpeResult:
    """
    Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014, D9): PSR evaluated at the
    expected maximum Sharpe ratio achievable by chance across n_trials.

    Args:
        sr_hat: Non-annualized (per-period) sample Sharpe ratio of the SELECTED
            (best) strategy (ddof=1)
        skew: Sample skewness (gamma3) of the selected strategy's returns
        kurtosis_raw_value: RAW (Pearson) sample kurtosis (gamma4, normal = 3) of
            the selected strategy's returns
        n_periods: Number of return observations (T) for the selected strategy
        n_trials: Number of independent trials (N) searched (e.g. grid size, or
            the D5 participation-ratio N_eff for a correlated grid)
        sr_variance: V[SR_hat], the variance of the Sharpe ratio estimator used to
            scale expected_max_std_normal(n_trials) into SR0. This is a PLUGGABLE
            component (tracked for a future 2025 Lopez de Prado-Lipton-Zoonekynd
            variant, not implemented here): when omitted, defaults to the 2014
            in-sample estimate sharpe_variance_factor(sr_hat, skew,
            kurtosis_raw_value) / (n_periods - 1).

    Returns:
        DeflatedSharpeResult with sr0 (the deflation benchmark) and dsr

    Raises:
        ValueError: If n_periods < 2, n_trials <= 1, sr_variance <= 0 (explicit or
            derived), or the derived variance factor is <= 0

    Formula:
        E_N = expected_max_std_normal(n_trials)
        SR0 = sqrt(sr_variance) * E_N
        DSR = probabilistic_sharpe_ratio(sr_hat, SR0, skew, kurtosis_raw_value, n_periods)
    """
    if sr_variance is None:
        variance_component = sharpe_variance_factor(sr_hat, skew, kurtosis_raw_value)
        if variance_component <= 0:
            raise ValueError(
                f"variance factor {variance_component:.6g} <= 0 -- the default in-sample "
                "sr_variance is undefined for this moments/Sharpe combination; pass sr_variance "
                "explicitly if a different estimate is intended"
            )
        sr_variance = variance_component / (n_periods - 1)
    elif sr_variance <= 0:
        raise ValueError(f"sr_variance must be positive, got {sr_variance}")

    expected_max_sr = expected_max_std_normal(n_trials)
    sr0 = float(np.sqrt(sr_variance) * expected_max_sr)
    dsr = probabilistic_sharpe_ratio(sr_hat, sr0, skew, kurtosis_raw_value, n_periods)

    return DeflatedSharpeResult(
        sr_hat=sr_hat,
        skew=skew,
        kurtosis_raw=kurtosis_raw_value,
        n_periods=n_periods,
        n_trials=n_trials,
        sr_variance=sr_variance,
        expected_max_sr=expected_max_sr,
        sr0=sr0,
        dsr=dsr,
    )


def minimum_backtest_length(n_trials: int, sr_target: float = 1.0) -> MinBtlResult:
    """
    Minimum Backtest Length (M3): the track record length (in years) needed before
    the expected maximum Sharpe ratio achievable by chance across n_trials falls
    below sr_target (Bailey/Borwein/Lopez de Prado/Zhu, AMS Notices 61(5), Thm 3.1
    Eq 3.2). WARNING only -- never a validation gate.

    Args:
        n_trials: Number of independent trials searched (N)
        sr_target: Target (annualized) Sharpe ratio the backtest should be able to
            distinguish from chance. Default 1.0 (the preprint's Fig. 2 setting).

    Returns:
        MinBtlResult with the estimate (min_btl_years) and the paper's loose upper
        bound (upper_bound_years); min_btl_years <= upper_bound_years always

    Raises:
        ValueError: If n_trials <= 1 or sr_target <= 0

    Formula:
        E_N = expected_max_std_normal(n_trials)
        MinBTL = (E_N / SR_target)^2 years  <  2 * ln(N) / SR_target^2
    """
    if n_trials <= 1:
        raise ValueError(f"n_trials must be > 1, got {n_trials}")
    if sr_target <= 0:
        raise ValueError(f"sr_target must be positive, got {sr_target}")

    expected_max_sr = expected_max_std_normal(n_trials)
    min_btl_years = float((expected_max_sr / sr_target) ** 2)
    upper_bound_years = float(2.0 * np.log(n_trials) / sr_target**2)

    return MinBtlResult(
        n_trials=n_trials,
        sr_target=sr_target,
        expected_max_sr=expected_max_sr,
        min_btl_years=min_btl_years,
        upper_bound_years=upper_bound_years,
    )


def participation_ratio(correlation_matrix: np.ndarray) -> ParticipationRatioResult:
    """
    N_eff = participation ratio of a (symmetric) correlation matrix (D5), computed
    in the Frobenius form -- no eigendecomposition, O(N^2):

        N_eff = (sum lambda)^2 / sum(lambda^2) = tr(R)^2 / ||R||_F^2

    using the identities sum(lambda) = tr(R) = N and sum(lambda^2) = ||R||_F^2
    (both hold because R is symmetric). This is the PARTICIPATION RATIO, NOT the
    Roy-Vetterli "effective rank" (a different, Shannon-entropy quantity) -- and it
    is NEVER clamped by min(N, T): by Cauchy-Schwarz, N_eff <= rank(R) <= T-1
    already, so a clamp there could only hide a bug (assert the invariant at the
    call site, where T is known, instead).

    Args:
        correlation_matrix: Square, symmetric correlation matrix (N x N)

    Returns:
        ParticipationRatioResult with n_eff and the average pairwise correlation

    Raises:
        ValueError: If correlation_matrix is not square, is empty, or has a zero
            Frobenius norm
    """
    r = np.asarray(correlation_matrix, dtype=float)
    if r.ndim != 2 or r.shape[0] != r.shape[1]:
        raise ValueError(f"correlation_matrix must be square, got shape {r.shape}")

    n = r.shape[0]
    if n == 0:
        raise ValueError("correlation_matrix must be non-empty")

    trace = float(np.trace(r))
    frobenius_sq = float(np.sum(r * r))
    if frobenius_sq <= 0:
        raise ValueError("correlation_matrix has zero Frobenius norm")

    n_eff = trace * trace / frobenius_sq

    if n == 1:
        avg_pairwise_correlation = 1.0
    else:
        off_diagonal_sum = float(r.sum()) - trace
        avg_pairwise_correlation = off_diagonal_sum / (n * (n - 1))

    return ParticipationRatioResult(n_eff=n_eff, n_measured=n, avg_pairwise_correlation=avg_pairwise_correlation)


def compute_lsm_metrics(
    log_returns_array: np.ndarray,
    f: float,
    largest_log_loss: Optional[float] = None,
    use_permutations: bool = True,
    confidence: float = 0.95,
    error: Optional[float] = None,
    periods_per_year: Optional[int] = None,
    horizon_bars: Optional[int] = None,
    ruin_threshold: float = 0.5,
) -> LSMMetricsResult:
    """
    Compute comprehensive LSM metrics for a trading strategy using log returns with permutation-based drawdown

    Args:
        log_returns_array: Array of trade log returns
        f: Fraction of capital risked (where f=1 means 100% capital)
        largest_log_loss: Largest single-trade loss as a positive log magnitude (calculated if not provided)
        use_permutations: If True, use Monte Carlo permutations for max drawdown calculation
        confidence: Confidence level for permutation-based max drawdown
        error: Error margin for Monte Carlo simulation. Omitted resolves to the
            adaptive rank-error default.
        periods_per_year: BARS per year. Also drives the Sharpe-ratio annualization
            below (unaffected by whether a CAGR horizon is supplied) — defaults to
            365 for THAT purpose only when omitted, matching historical behaviour;
            for max_dd's vince_drawdown_risk call it is forwarded as-is (pass it
            together with horizon_bars, or omit both).
        horizon_bars: F7-c: number of bars the calibration window spans. See
            periods_per_year; pass both or neither.
        ruin_threshold: Ruin threshold for vince_drawdown_risk

    Returns:
        LSMMetricsResult containing all LSM metrics with permutation-based max drawdown
    """
    if largest_log_loss is None:
        largest_log_loss = float(-np.min(log_returns_array)) if np.min(log_returns_array) < 0 else 1.0

    # Compute LSM metrics using log returns
    hpr_array = compute_hpr(log_returns_array, f, largest_log_loss)
    ghpr_value = compute_ghpr(log_returns_array, f, largest_log_loss)
    twr_value = time_weighted_return(log_returns_array, f, largest_log_loss)
    egm_value = geometric_mean(hpr_array)

    # Permutation-based max drawdown of the sized account (the HPR equity path of this f)
    max_dd_value = max_drawdown(
        np.log(hpr_array),
        use_permutations=use_permutations,
        confidence=confidence,
        error=error,
        periods_per_year=periods_per_year,
        horizon_bars=horizon_bars,
        ruin_threshold=ruin_threshold,
    )

    romad_value = romad(egm_value, max_dd_value)
    pf_value = profit_factor(log_returns_array)  # Note: profit_factor should handle log returns
    # Sharpe's annualization rate is independent of the (possibly omitted) CAGR
    # horizon above — historically this call always got a concrete periods_per_year
    # (the function-level default was 365), so an omitted rate here still resolves
    # to 365 rather than silently de-annualizing Sharpe.
    sharpe_periods_per_year = periods_per_year if periods_per_year is not None else 365
    sharpe_value = sharpe_ratio(log_returns_array, annualize=True, periods_per_year=sharpe_periods_per_year)

    return LSMMetricsResult(
        f_fraction=f,
        largest_log_loss=largest_log_loss,
        n_trades=len(log_returns_array),
        hpr_mean=float(np.mean(hpr_array)),
        ghpr=ghpr_value,
        twr=twr_value,
        egm=egm_value,
        max_drawdown=max_dd_value,
        romad=romad_value,
        profit_factor=pf_value,
        sharpe_ratio=sharpe_value,
        total_return=float(np.sum(log_returns_array)) if len(log_returns_array) > 0 else 0.0,
        use_permutations=use_permutations,
        confidence=confidence,
    )


def compute_portfolio_lsm_metrics(
    log_returns_matrix: np.ndarray,
    f_vector: np.ndarray,
    n_clusters: int = 10,
    use_car: bool = False,
    car_confidence: float = 0.95,
    ruin_threshold: float = 0.5,
    use_permutations: bool = True,
    confidence: float = 0.95,
    error: Optional[float] = None,
    periods_per_year: Optional[int] = None,
    horizon_bars: Optional[int] = None,
    random_state: Optional[int] = None,
) -> PortfolioLSMMetricsResult:
    """
    LSM analysis for portfolio of trading systems using empirical distributions and log returns with permutation-based drawdown

    Args:
        log_returns_matrix: 2D array where columns = systems, rows = trades (log returns)
        f_vector: Position size fractions for each system (where f=1 means 100% capital)
        n_clusters: Number of K-means clusters per system
        use_car: Whether to use CAR instead of MaxDD
        car_confidence: Confidence level for CAR calculation
        ruin_threshold: Fraction of initial capital defining ruin
        use_permutations: If True, use Monte Carlo permutations for max drawdown calculation
        confidence: Confidence level for permutation-based max drawdown
        error: Error margin for Monte Carlo simulation. Omitted resolves to the
            adaptive rank-error default.
        periods_per_year: F7-c: bars per year, required together with horizon_bars
            (or omit both) — drives both the max_dd and (when use_car) the CAR/CAGR
            vince_drawdown_risk calls below.
        horizon_bars: F7-c: number of bars the calibration window spans. See
            periods_per_year; pass both or neither.
        random_state: Seed of the drawdown/CAR permutation paths (None leaves them unseeded).

    Returns:
        PortfolioLSMMetricsResult with portfolio-level LSM metrics using permutation-based drawdown

    Process:
    1. Create K-means clusters for each system → empirical probabilities P_i
    2. Generate all scenario combinations → joint probabilities probₖ = ∏ᵢ P_i
    3. Calculate weighted GHPR: ∏ₖ HPRₖ^probₖ (each HPR raised to empirical probability)
    4. Compute portfolio-level risk metrics using aggregate equity curve with permutations
    """
    # Ensure 2D matrix
    if log_returns_matrix.ndim == 1:
        log_returns_matrix = log_returns_matrix.reshape(-1, 1)

    n_trades, n_systems = log_returns_matrix.shape

    # Calculate largest log loss vector
    largest_log_loss_vector = _largest_log_loss_vector(log_returns_matrix)

    scenario_combinations = _portfolio_scenario_combinations(log_returns_matrix, n_clusters)

    # Calculate weighted GHPR
    weighted_ghpr = compute_weighted_ghpr(scenario_combinations, f_vector, largest_log_loss_vector)

    # Sized account per trade (HPR equity path of this f vector) for the drawdown/CAR analysis
    account_hprs = compute_account_hprs(log_returns_matrix, f_vector, largest_log_loss_vector)
    if np.any(account_hprs <= 0):
        raise ValueError("HPR values must be positive. Reduce f or check log returns data.")
    portfolio_log_returns = np.log(account_hprs)

    # Simulate portfolio equity curve
    equity_curve = simulate_aggregate_equity(f_vector, scenario_combinations, largest_log_loss_vector)

    # Calculate portfolio metrics using permutation-based max drawdown on log returns
    max_dd_value = max_drawdown(
        portfolio_log_returns,  # Pass log returns, not equity curve
        use_permutations=use_permutations,
        confidence=confidence,
        error=error,
        periods_per_year=periods_per_year,
        horizon_bars=horizon_bars,
        ruin_threshold=ruin_threshold,
        random_state=random_state,
    )

    if use_car:
        risk_metric, vince_rrr, ruin_risk = _portfolio_car_risk(
            portfolio_log_returns, car_confidence, horizon_bars, periods_per_year, ruin_threshold, random_state
        )
        risk_metric_name = "car"
    else:
        risk_metric = max_dd_value
        risk_metric_name = "max_dd"
        vince_rrr = np.nan
        ruin_risk = np.nan

    # RoMaD calculation
    romad_value = romad(weighted_ghpr - 1.0, risk_metric)

    return PortfolioLSMMetricsResult(
        weighted_ghpr=weighted_ghpr,
        max_drawdown=max_dd_value,
        romad=romad_value,
        total_return=(equity_curve[-1] / equity_curve[0]) - 1 if len(equity_curve) > 0 else 0.0,
        n_scenarios=len(scenario_combinations),
        n_systems=n_systems,
        f_vector=f_vector,
        largest_log_loss_vector=largest_log_loss_vector,
        vince_rrr=vince_rrr,
        ruin_risk=ruin_risk,
        risk_metric_value=risk_metric,
        risk_metric_name=risk_metric_name,
        use_permutations=use_permutations,
        confidence=confidence,
    )


def _portfolio_scenario_combinations(log_returns_matrix: np.ndarray, n_clusters: int) -> List[ScenarioCombination]:
    """Build the per-system empirical distributions and their joint scenario combinations."""
    n_systems = log_returns_matrix.shape[1]
    # Create empirical distributions
    distributions = []
    for k in range(n_systems):
        dist = create_empirical_distribution(log_returns_matrix[:, k], n_clusters)
        distributions.append(dist)

    # Generate scenario combinations
    return generate_scenario_combinations(distributions)


def _largest_log_loss_vector(log_returns_matrix: np.ndarray) -> np.ndarray:
    """Largest log loss per system column (1.0 for a system that never loses)."""
    n_systems = log_returns_matrix.shape[1]
    return np.array(
        [
            float(-np.min(log_returns_matrix[:, k])) if np.min(log_returns_matrix[:, k]) < 0 else 1.0
            for k in range(n_systems)
        ]
    )


def _portfolio_car_risk(
    portfolio_log_returns: np.ndarray,
    car_confidence: float,
    horizon_bars: Optional[int],
    periods_per_year: Optional[int],
    ruin_threshold: float,
    random_state: Optional[int],
) -> Tuple[float, float, float]:
    """Return (CAR, guarded RRR, ruin risk) of the portfolio from the Vince drawdown engine."""
    [vince_result] = vince_drawdown_risk(
        log_returns_array=[portfolio_log_returns],
        confidence=car_confidence,
        horizon_bars=horizon_bars,
        periods_per_year=periods_per_year,
        is_log_returns=True,  # Log returns, not P&L values
        ruin_threshold=ruin_threshold,
        random_state=random_state,
    )
    risk_metric = vince_result.car  # Access as attribute, not dict key
    # WS.F7c-f2: same NaN->-inf guard as metrics.py:1038 / optimization.py:431 —
    # rrr is NaN whenever no horizon was supplied to vince_drawdown_risk (no
    # periods_per_year/horizon_bars), and an un-guarded NaN here would silently
    # propagate into any portfolio verdict that consumes vince_rrr.
    vince_rrr = float(vince_result.rrr) if not np.isnan(vince_result.rrr) else float(-np.inf)
    ruin_risk = vince_result.ruin_risk  # Access as attribute, not dict key
    return risk_metric, vince_rrr, ruin_risk


def simulate_equity_curve(
    log_returns_array: np.ndarray, f: float, largest_log_loss: float, initial_capital: float = 10000
) -> np.ndarray:
    """
    Simulate equity curve from log returns using position sizing

    Args:
        log_returns_array: Array of trade log returns
        f: Position size fraction (where f=1 means 100% capital)
        largest_log_loss: Largest single-trade loss as a positive log magnitude
        initial_capital: Starting capital

    Returns:
        Array of equity values over time
    """
    hpr_array = compute_hpr(log_returns_array, f, largest_log_loss)
    equity_curve = np.zeros(len(hpr_array) + 1)
    equity_curve[0] = initial_capital

    for i, hpr in enumerate(hpr_array):
        equity_curve[i + 1] = equity_curve[i] * hpr

    return equity_curve


def calculate_romad_from_returns(
    returns: Union[pd.Series, np.ndarray],
    return_type: str = "log",
    use_permutations: bool = True,
    confidence: float = 0.95,
    error: Optional[float] = None,
    periods_per_year: Optional[int] = None,
    horizon_bars: Optional[int] = None,
    ruin_threshold: float = 0.5,
) -> float:
    """
    Calculate Return over Maximum Drawdown (RoMaD) from a returns series.

    WARNING: the two paths use DIFFERENT drawdown conventions. The denominator is
    ``calculate_max_drawdown_from_returns`` with the same arguments, so:
        - Historical, ``return_type="log"``: total LOG return divided by a LOG-unit
          drawdown measured from the first observed bar (a first-bar loss is ignored).
          ``[0.1, -0.05, 0.02]`` -> 0.07 / 0.05 = 1.4.
        - Historical, ``return_type="simple"``: compounded simple return divided by a
          simple-fraction drawdown, also from the first observed bar.
        - Permutation (``use_permutations=True``): total return (log or simple, per
          ``return_type``) divided by Vince's SIMPLE-fraction drawdown anchored at the
          starting equity. ``[-0.2]`` (log) -> -0.2 / (1 - e^-0.2) = -1.1033.
    A non-positive drawdown returns the total return if positive, else 0.0
    (``[-0.1, 0.05, 0.02]`` historical log -> 0.0). Unifying the conventions changes
    RoMaD values and is an owner decision (docs/KNOWN_ISSUES.md).

    Callers (via ``calculate_performance_metrics(MetricType.ROMAD)``): the optimizer and
    the tester / walk-forward / position-sizing OOS scoring (permutation branch); the
    monkey test and the WF-permutation layer (historical log branch).

    Args:
        returns: Series or array of returns
        return_type: Type of returns ('log' for log returns, 'simple' for arithmetic returns)
        use_permutations: If True, use Monte Carlo permutations for drawdown; if False, use historical
        confidence: Confidence level for permutation-based max drawdown (percentile)
        error: Error margin for Monte Carlo simulation. Omitted resolves to the
            adaptive rank-error default.
        periods_per_year: F7-c: bars per year, required together with horizon_bars
            (or omit both).
        horizon_bars: F7-c: number of bars the calibration window spans. See
            periods_per_year; pass both or neither.
        ruin_threshold: Ruin threshold for vince_drawdown_risk (not used for max drawdown)

    Returns:
        RoMaD ratio

    Formula:
        RoMaD = total_return / max_drawdown (using permutation-based max drawdown)
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)

    if len(returns_array) == 0:
        return 0.0

    if return_type == "log":
        # For log returns: cumulative sum gives total log return
        cumulative_returns = np.cumsum(returns_array)
        total_return = cumulative_returns[-1] if len(cumulative_returns) > 0 else 0.0

        # Calculate maximum drawdown using permutations (new method)
        max_drawdown = calculate_max_drawdown_from_returns(
            returns,
            return_type=return_type,
            use_permutations=use_permutations,
            confidence=confidence,
            error=error,
            periods_per_year=periods_per_year,
            horizon_bars=horizon_bars,
            ruin_threshold=ruin_threshold,
        )

    else:  # simple returns
        # For simple returns: cumulative product gives total return
        cumulative_returns = np.cumprod(1 + returns_array) - 1
        total_return = cumulative_returns[-1] if len(cumulative_returns) > 0 else 0.0

        # Calculate maximum drawdown using permutations (new method)
        max_drawdown = calculate_max_drawdown_from_returns(
            returns,
            return_type=return_type,
            use_permutations=use_permutations,
            confidence=confidence,
            error=error,
            periods_per_year=periods_per_year,
            horizon_bars=horizon_bars,
            ruin_threshold=ruin_threshold,
        )

    # Handle edge cases
    if max_drawdown > 0:
        return float(total_return / max_drawdown)
    else:
        return float(total_return) if total_return > 0 else 0.0


def calculate_romad_car_from_returns(
    returns: Union[pd.Series, np.ndarray],
    return_type: str = "log",
    confidence: float = 0.95,
    error: Optional[float] = None,
    periods_per_year: Optional[int] = None,
    horizon_bars: Optional[int] = None,
    ruin_threshold: float = 0.5,
) -> float:
    """
    Calculate the Vince CAGR/CAR return-over-risk ratio (RoMaD-CAR) from a returns series.

    This is the permutation-based CAR ratio (Vince RRR) — the SAME value the optimizer
    stores under the "romad_car" key (see optimization.py). It is intentionally distinct
    from the analytic RoMaD (total_return / max_drawdown) computed by
    calculate_romad_from_returns; keeping them separate is the B1 key-disambiguation.

    Args:
        returns: Series or array of per-trade returns
        return_type: 'log' for log returns, 'simple' for arithmetic returns
        confidence: Quantile for the CAR estimate
        error: Error margin for the Monte Carlo CAR estimate. Omitted resolves to
            the adaptive rank-error default.
        periods_per_year: F7-c: bars per year, required together with horizon_bars
            (or omit both). This function's whole purpose is the CAGR/CAR ratio,
            so an omitted horizon here means the reported RRR is -inf (the same
            "not usable" sentinel already returned for fewer than 2 trades or a
            NaN rrr) rather than a fabricated ratio.
        horizon_bars: F7-c: number of bars the calibration window spans. See
            periods_per_year; pass both or neither.
        ruin_threshold: Fraction of initial equity defining ruin

    Returns:
        Vince RRR (CAGR/CAR ratio); -inf if it cannot be computed (fewer than 2
        trades, no horizon supplied, or a NaN rrr)
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)
    if len(returns_array) < 2:
        return float(-np.inf)

    [vince_result] = vince_drawdown_risk(
        log_returns_array=[returns_array],
        confidence=confidence,
        error=error,
        periods_per_year=periods_per_year,
        horizon_bars=horizon_bars,
        is_log_returns=(return_type == "log"),
        ruin_threshold=ruin_threshold,
    )
    return float(vince_result.rrr) if not np.isnan(vince_result.rrr) else float(-np.inf)


def calculate_sharpe_from_returns(returns: Union[pd.Series, np.ndarray], risk_free_rate: float = 0.0) -> float:
    """
    Calculate Sharpe ratio from returns series.

    Args:
        returns: Series or array of returns (any type)
        risk_free_rate: Risk-free rate (annualized)

    Returns:
        Sharpe ratio

    Formula:
        Sharpe = (mean_return - risk_free_rate) / std_return
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)

    if len(returns_array) == 0:
        return 0.0

    # Need at least 2 data points to calculate standard deviation
    if len(returns_array) < 2:
        return 0.0

    mean_return = float(np.mean(returns_array))
    std_return = float(np.std(returns_array, ddof=1))

    if std_return == 0:
        return 0.0

    return (mean_return - risk_free_rate) / std_return


def calculate_total_return_from_returns(returns: Union[pd.Series, np.ndarray], return_type: str = "log") -> float:
    """
    Calculate total return from returns series.

    Args:
        returns: Series or array of returns
        return_type: Type of returns ('log' for log returns, 'simple' for arithmetic returns)

    Returns:
        Total return
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)

    if len(returns_array) == 0:
        return 0.0

    if return_type == "log":
        # For log returns: sum gives total log return
        return float(np.sum(returns_array))
    else:  # simple returns
        # For simple returns: cumulative product
        return float(np.prod(1 + returns_array) - 1)


def calculate_max_drawdown_from_returns(
    returns: Union[pd.Series, np.ndarray],
    return_type: str = "log",
    use_permutations: bool = True,
    confidence: float = 0.95,
    error: Optional[float] = None,
    periods_per_year: Optional[int] = None,
    horizon_bars: Optional[int] = None,
    ruin_threshold: float = 0.5,
) -> float:
    """
    Maximum drawdown of a returns series; units and reference point depend on the branch.

    Convention (deliberately different from ``max_drawdown``; the owner keeps them
    separate):
        - Historical, ``return_type="log"``: max of ``log_drawdown_path`` -> reference
          point is the FIRST OBSERVED BAR (a first-bar loss is NOT a drawdown) and the
          result is in LOG units, not a fraction. ``[-0.1, 0.05, 0.02]`` -> 0.0;
          ``[0.1, -0.05, 0.02]`` -> 0.05 (``max_drawdown`` gives 0.0488).
        - Historical, ``return_type="simple"``: simple-fraction drawdown of the
          compounded equity, also from the first observed bar.
        - Permutation (``use_permutations=True``): the ``confidence`` quantile of
          ``vince_drawdown_risk``'s per-path max drawdown, anchored at the starting
          equity, SIMPLE fraction. No length-1 short-circuit: ``[-0.2]`` -> 0.1813
          (= 1 - e^-0.2), where ``max_drawdown`` returns 0.0.

    Callers: ``calculate_romad_from_returns`` (denominator) and
    ``calculate_performance_metrics(MetricType.MAX_DRAWDOWN)`` (optimizer, tester,
    walk-forward, position sizing, monkey test, WF-permutation).

    Args:
        returns: Series or array of returns
        return_type: Type of returns ('log' for log returns, 'simple' for arithmetic returns)
        use_permutations: If True, use Monte Carlo permutations; if False, use historical max
        confidence: Confidence level for permutation-based max drawdown (percentile)
        error: Error margin for Monte Carlo simulation. Omitted resolves to the
            adaptive rank-error default.
        periods_per_year: F7-c: bars per year, required together with horizon_bars
            (or omit both).
        horizon_bars: F7-c: number of bars the calibration window spans. See
            periods_per_year; pass both or neither.
        ruin_threshold: Ruin threshold for vince_drawdown_risk (not used for max drawdown)

    Returns:
        Maximum drawdown: LOG units on the historical log branch, a simple fraction on the
        historical simple and permutation branches
    """
    returns_array = np.asarray(returns.values if isinstance(returns, pd.Series) else returns)

    if len(returns_array) == 0:
        return 0.0

    if not use_permutations:
        # Historical calculation (original method)
        if return_type == "log":
            # For log returns: log-unit drawdown, not anchored at the origin
            return float(np.max(log_drawdown_path(returns_array)))

        else:  # simple returns
            # For simple returns
            equity_curve = np.cumprod(1 + returns_array)
            running_max = np.maximum.accumulate(equity_curve)
            drawdowns = (running_max - equity_curve) / running_max
            return float(np.max(drawdowns)) if len(drawdowns) > 0 else 0.0

    # Monte Carlo permutation-based calculation
    is_log = return_type == "log"

    [vince_result] = vince_drawdown_risk(
        log_returns_array=[returns_array],
        confidence=confidence,
        error=error,
        periods_per_year=periods_per_year,
        horizon_bars=horizon_bars,
        initial_capital=1.0,  # Normalized starting point
        is_log_returns=is_log,
        ruin_threshold=ruin_threshold,
    )

    # Return the confidence percentile of drawdown distribution
    return float(vince_result.max_dd)  # Access as attribute, not dict key


def calculate_performance_metrics(
    returns: Union[pd.Series, np.ndarray],
    metric: MetricType = MetricType.ROMAD,
    return_type: str = "log",
    risk_free_rate: float = 0.0,
    use_permutations: bool = True,
    confidence: float = 0.95,
    error: Optional[float] = None,
    periods_per_year: Optional[int] = None,
    horizon_bars: Optional[int] = None,
    ruin_threshold: float = 0.5,
) -> float:
    """
    Unified function to calculate performance metrics from returns with permutation support.

    Args:
        returns: Series or array of returns
        metric: Performance metric to calculate ('romad', 'sharpe', 'total_return', 'max_drawdown')
        return_type: Type of returns ('log' for log returns, 'simple' for arithmetic returns)
        risk_free_rate: Risk-free rate for Sharpe ratio calculation
        use_permutations: If True, use Monte Carlo permutations for drawdown calculations
        confidence: Confidence level for permutation-based calculations
        error: Error margin for Monte Carlo simulation. Omitted resolves to the
            adaptive rank-error default.
        periods_per_year: F7-c: bars per year, required together with horizon_bars
            (or omit both) — feeds the ROMAD/ROMAD_CAR/MAX_DRAWDOWN branches only;
            SHARPE_RATIO and TOTAL_RETURN never touch vince_drawdown_risk.
        horizon_bars: F7-c: number of bars the calibration window spans. See
            periods_per_year; pass both or neither.
        ruin_threshold: Ruin threshold for vince_drawdown_risk

    Returns:
        Performance metric value
    """
    if metric == MetricType.ROMAD:
        return calculate_romad_from_returns(
            returns,
            return_type,
            use_permutations=use_permutations,
            confidence=confidence,
            error=error,
            periods_per_year=periods_per_year,
            horizon_bars=horizon_bars,
            ruin_threshold=ruin_threshold,
        )
    elif metric == MetricType.ROMAD_CAR:
        return calculate_romad_car_from_returns(
            returns,
            return_type,
            confidence=confidence,
            error=error,
            periods_per_year=periods_per_year,
            horizon_bars=horizon_bars,
            ruin_threshold=ruin_threshold,
        )
    elif metric == MetricType.SHARPE_RATIO:
        return calculate_sharpe_from_returns(returns, risk_free_rate)
    elif metric == MetricType.TOTAL_RETURN:
        return calculate_total_return_from_returns(returns, return_type)
    elif metric == MetricType.MAX_DRAWDOWN:
        return calculate_max_drawdown_from_returns(
            returns,
            return_type,
            use_permutations=use_permutations,
            confidence=confidence,
            error=error,
            periods_per_year=periods_per_year,
            horizon_bars=horizon_bars,
            ruin_threshold=ruin_threshold,
        )
    else:
        # Fallback for unknown metrics
        raise ValueError(f"Unknown metric type: {metric}. Available metrics: {list(MetricType)}")
