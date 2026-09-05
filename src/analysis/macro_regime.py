"""
Walk-Forward Macro Regime Detection

Consumes the macro-pipeline macro feature matrix (wide CSV, one row per business day,
date-indexed) and detects macro regimes with a GaussianHMM fitted strictly
walk-forward: at each refit date T the scaler and the HMM are fitted on data
up to (and excluding) T only, and every day is scored with the model in force
using data up to that day. Unlike ``RegimeDetector.detect_regimes`` (which fits
on the whole dataset — in-sample, with lookahead), states produced here are
usable as point-in-time signals.

NaN policy: macro-pipeline already forward-fills gaps up to 3 business days at build
time; this module drops any row with a NaN in the selected feature subset, so
the effective start of a run is the max of the selected columns' first-valid
dates (e.g. ``brecha_level`` starts 2013, so the default preset starts there).

State-label continuity: raw HMM state numbers are arbitrary per fit. Each
refit's states are relabeled by sorting on the training-window mean of a
designated label feature (default ``vix_level``) in original units, ascending:
state 0 is always the calmest regime, state k-1 the most stressed. ``vix_level``
is chosen because it is present in every preset with deep history, is monotone
in risk appetite, and its per-state mean is directly interpretable.

Presets: ``GLOBAL_FEATURES`` / ``GLOBAL_FEATURES_START`` with ``global_config()``
(label feature ``nasdaq_rvol21``) is the OFFICIAL global preset; it aliases
``GLOBAL_EQUITY_FEATURES``. ``GLOBAL_CHANGE_FEATURES`` is the smaller change/vol
preset it was compared against; ``DEFAULT_FEATURES`` / ``DEFAULT_START`` is the
original level-based preset, kept for backward compatibility.
"""

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler

# Contract with macro-pipeline's matrix builder, schema v4 (29 columns, exact on-disk order
# after the date index; docs/plans/macro-regime-feature-matrix.md). Earlier schemas
# (v1: 14 columns, v2: 22 columns, v3: 27 columns) are rejected by
# ``load_macro_matrix`` because the newer columns are missing.
EXPECTED_MATRIX_COLUMNS: Tuple[str, ...] = (
    "ust_10y2y_level",
    "ust_10y3m_level",
    "dfii10_level",
    "dfii10_d21",
    "t10yie_level",
    "t10yie_d21",
    "hy_oas_level",
    "hy_oas_d21",
    "baa10y_level",
    "baa10y_d21",
    "vix_level",
    "nasdaq_logret21",
    "nasdaq_rvol21",
    "dtwexbgs_logchg21",
    "wti_logchg21",
    "brl_logchg21",
    "mxn_logchg21",
    "spx_logret21",
    "spx_rvol21",
    "eem_logret21",
    "gold_logchg21",
    "copper_gold_logchg21",
    "riesgo_pais_level",
    "riesgo_pais_d21",
    "riesgo_pais_logchg21",
    "paridad_avg_level",
    "ar_curve_slope_level",
    "brecha_level",
    "brecha_d21",
)

# Deep-history level preset (v1 era), kept for backward compatibility. Prefer
# ``GLOBAL_CHANGE_FEATURES`` / ``global_config()`` for new runs: on the v1 run this
# preset's level features made the HMM segment the sample into eras (a level like
# ``dfii10_level`` drifts for years) and settle into an absorbing state.
# hy_oas_level/hy_oas_d21 are deliberately excluded: they only start 2023-09, and
# under the any-NaN row-drop policy including them would collapse the window to
# 2023+ instead of 2013 (brecha_level start). Pass them explicitly for subsets that
# start after 2023-10.
DEFAULT_FEATURES: Tuple[str, ...] = (
    "dfii10_level",
    "dfii10_d21",
    "t10yie_level",
    "vix_level",
    "dtwexbgs_logchg21",
    "brecha_level",
)

DEFAULT_START: str = "2013-01-01"

# Global change/vol preset (baseline). Global-only block: no Argentina columns, so
# the window is not truncated by brecha_level (2013) or riesgo_pais. Uses 21-day
# changes, log-returns and realized vol instead of levels, so the HMM tracks
# stress/calm cycles rather than secular eras. ``ust_10y2y_level`` is the one level
# kept: the curve slope is mean-reverting and bounded, so it does not create an
# absorbing state. States are labeled by ``nasdaq_rvol21`` (see ``global_config``).
# Verified 2026-09-03 on macro-pipeline data/matrix/2026-09-03/r1: 220 refits, 111 regime
# runs, median run length 23 days.
GLOBAL_CHANGE_FEATURES: Tuple[str, ...] = (
    "ust_10y2y_level",
    "dfii10_d21",
    "baa10y_d21",
    "nasdaq_logret21",
    "nasdaq_rvol21",
    "dtwexbgs_logchg21",
)

# Effective start of the global preset: dtwexbgs_logchg21 first valid 2006-01-31
# (nasdaq_rvol21 starts 2000-02, the rest earlier), so the first full row is 2006-02-01.
GLOBAL_START: str = "2006-02-01"

# Global equity preset: the change/vol preset plus S&P 500 21-day log-return and
# realized vol and the EEM (emerging markets ETF) 21-day log-return, so equity
# stress is read from broad and EM indices and not only from the Nasdaq.
# Verified 2026-09-05 on macro-pipeline data/matrix/2026-09-05/r1 against the change/vol
# preset (same window 2006-02-01..2026-09-02, 220 refits each): 122 regime runs,
# median 22 days; the stress state is sharper (2.1% occupancy, avg 78 days, S&P
# realized vol ~0.40, Baa spread widening, EM and USD moving against risk) and
# covers the whole 2020 episode (68 days vs 41) with no stress days in 2009/2013
# where the smaller preset flagged 42. The two agree on stress-vs-not 98% of days.
GLOBAL_EQUITY_FEATURES: Tuple[str, ...] = GLOBAL_CHANGE_FEATURES + (
    "spx_logret21",
    "spx_rvol21",
    "eem_logret21",
)

# Effective start of the equity preset: eem_logret21 starts 2003-05, so
# dtwexbgs_logchg21 (first valid 2006-01-31) remains the binding constraint.
GLOBAL_EQUITY_START: str = "2006-02-01"

# OFFICIAL global preset (decision 2026-09-05): the equity preset. Known limit: with a
# 756-day training window from 2006-02 the first scored state is early 2009, so the
# 2008 crisis is never scored; moving the USD leg to brl/mxn (from 2000) would push
# the start to 2003 and is the recorded follow-up.
GLOBAL_FEATURES: Tuple[str, ...] = GLOBAL_EQUITY_FEATURES
GLOBAL_FEATURES_START: str = GLOBAL_EQUITY_START


def load_macro_matrix(path: Union[str, Path]) -> pd.DataFrame:
    """
    Load a macro-pipeline macro matrix CSV as a date-indexed DataFrame.

    Validates the expected column set: missing expected columns raise ValueError,
    unknown extra columns are tolerated with a warning and kept. Rows are sorted
    ascending by date; NaN cells are preserved (selection applies the NaN policy).
    """
    frame = pd.read_csv(path, index_col=0, parse_dates=True)
    frame.index.name = "date"

    missing = [col for col in EXPECTED_MATRIX_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Macro matrix at {path} is missing expected columns: {missing}")

    extra = [col for col in frame.columns if col not in EXPECTED_MATRIX_COLUMNS]
    if extra:
        warnings.warn(f"Macro matrix at {path} has unknown extra columns (kept): {extra}", stacklevel=2)

    return frame.sort_index()


def select_features(
    matrix: pd.DataFrame,
    features: Optional[Sequence[str]] = None,
    start: Optional[str] = None,
) -> pd.DataFrame:
    """
    Select a feature subset and time window from the macro matrix.

    Rows with any NaN in the selected subset are dropped (macro-pipeline already applied
    its bounded forward-fill at build time), so the effective start date is the
    max of the selected columns' first-valid dates — later than ``start`` when a
    feature's history begins after it.
    """
    selected_features = list(features) if features is not None else list(DEFAULT_FEATURES)
    start_date = start if start is not None else DEFAULT_START

    unknown = [col for col in selected_features if col not in matrix.columns]
    if unknown:
        raise ValueError(f"Requested features not present in matrix: {unknown}")

    selected = matrix.loc[matrix.index >= pd.Timestamp(start_date), selected_features].dropna()
    if selected.empty:
        raise ValueError(
            f"Feature selection produced an empty frame (features={selected_features}, start={start_date})"
        )
    return selected


@dataclass
class WalkForwardConfig:
    """Configuration for the walk-forward regime fit loop."""

    min_train_days: int = 756
    refit_every: int = 21
    n_states_range: Tuple[int, int] = (2, 4)
    n_iter: int = 200
    random_state: int = 42
    covariance_type: str = "full"
    label_feature: str = "vix_level"

    def __post_init__(self) -> None:
        if self.min_train_days <= 0:
            raise ValueError("min_train_days must be a positive integer")
        if self.refit_every <= 0:
            raise ValueError("refit_every must be a positive integer")
        if self.n_states_range[0] < 2 or self.n_states_range[0] > self.n_states_range[1]:
            raise ValueError("n_states_range must satisfy 2 <= min <= max")


def global_config() -> WalkForwardConfig:
    """
    Walk-forward config for the global presets (``GLOBAL_FEATURES`` and
    ``GLOBAL_CHANGE_FEATURES`` alike).

    States are relabeled by the training-window mean of ``nasdaq_rvol21``
    (realized 21-day Nasdaq volatility): it is part of the preset, monotone in
    stress, and its per-state mean reads directly as an annualized vol level.
    Every other knob keeps the ``WalkForwardConfig`` defaults.
    """
    return WalkForwardConfig(label_feature="nasdaq_rvol21")


@dataclass
class RefitRecord:
    """One scheduled refit: the model selected (or the carry-forward event)."""

    refit_date: pd.Timestamp
    n_states: int
    converged: bool
    carried_forward: bool
    bic_by_n_states: Dict[int, float]
    # Training-window mean of the label feature per relabeled state (original
    # units, ascending by construction). Empty when carried forward.
    label_feature_means: List[float] = field(default_factory=list)


@dataclass
class WalkForwardEvent:
    """Loggable event of the walk-forward loop (refit, refit_failure, non_convergence)."""

    date: pd.Timestamp
    kind: str
    detail: str


@dataclass
class RegimeStateProfile:
    """Per-state statistics of the last fit's training window, in original units."""

    state: int
    occupancy: float
    avg_duration: float
    feature_means: Dict[str, float]
    feature_stds: Dict[str, float]


@dataclass
class MacroRegimeResult:
    """
    Walk-forward regime detection output.

    ``states`` is indexed by date with columns: ``state`` (relabeled, stable
    meaning), ``raw_state`` (arbitrary per-fit HMM index), ``n_states`` (states
    of the model in force) and ``refit_date`` (last successful refit in force).
    Profiles and the transition matrix describe the LAST fit only.
    """

    states: pd.DataFrame
    refits: List[RefitRecord]
    events: List[WalkForwardEvent]
    state_profiles: List[RegimeStateProfile]
    transition_matrix: pd.DataFrame
    feature_names: List[str]
    label_feature: str

    @property
    def current_state(self) -> int:
        return int(self.states["state"].iloc[-1])

    @property
    def days_in_current_state(self) -> int:
        state_series = self.states["state"]
        changed = state_series != state_series.shift(1)
        last_change_pos = int(np.flatnonzero(changed.to_numpy())[-1])
        return len(state_series) - last_change_pos

    def to_csv(self, path: Union[str, Path]) -> None:
        """Export the daily state series (date, state, raw_state, n_states, refit_date)."""
        self.states.to_csv(path, index_label="date")

    def to_json(self, path: Union[str, Path]) -> None:
        """Export last-fit profiles, transition matrix, refit log and events."""
        payload = {
            "current_state": self.current_state,
            "current_state_date": str(self.states.index[-1].date()),
            "days_in_current_state": self.days_in_current_state,
            "label_feature": self.label_feature,
            "feature_names": self.feature_names,
            "n_states_last_fit": int(self.states["n_states"].iloc[-1]),
            "state_profiles": [
                {
                    "state": profile.state,
                    "occupancy": profile.occupancy,
                    "avg_duration": profile.avg_duration,
                    "feature_means": profile.feature_means,
                    "feature_stds": profile.feature_stds,
                }
                for profile in self.state_profiles
            ],
            "transition_matrix": self.transition_matrix.to_numpy().tolist(),
            "refits": [
                {
                    "refit_date": str(record.refit_date.date()),
                    "n_states": record.n_states,
                    "converged": record.converged,
                    "carried_forward": record.carried_forward,
                    "bic_by_n_states": {str(k): v for k, v in record.bic_by_n_states.items()},
                    "label_feature_means": record.label_feature_means,
                }
                for record in self.refits
            ],
            "events": [
                {"date": str(event.date.date()), "kind": event.kind, "detail": event.detail} for event in self.events
            ],
        }
        with open(path, "w") as handle:
            json.dump(payload, handle, indent=2)

    def summary(self) -> str:
        """Human-readable diagnostic: current regime, last-fit transition matrix and per-state feature means."""
        lines = [
            "Walk-forward macro regime summary",
            "=" * 60,
            f"Current regime: state {self.current_state} "
            f"(in force for {self.days_in_current_state} days, as of {self.states.index[-1].date()})",
            f"States relabeled ascending by training mean of '{self.label_feature}' "
            "(state 0 = calmest, highest = most stressed)",
            "",
            "Transition matrix (last fit, relabeled states):",
            self.transition_matrix.round(3).to_string(),
            "",
            "Per-state feature means (original units, last training window):",
        ]
        for profile in self.state_profiles:
            lines.append(
                f"  state {profile.state}: occupancy {profile.occupancy:.1%}, "
                f"avg duration {profile.avg_duration:.1f} days"
            )
            for name in self.feature_names:
                lines.append(
                    f"    {name}: mean {profile.feature_means[name]:+.4f}, std {profile.feature_stds[name]:.4f}"
                )
        return "\n".join(lines)


@dataclass
class _FittedRegimeModel:
    """Model in force between refits (internal)."""

    model: hmm.GaussianHMM
    scaler: StandardScaler
    relabel_map: Dict[int, int]
    refit_date: pd.Timestamp
    n_states: int
    train_frame: pd.DataFrame


class MacroRegimeWalkForward:
    """
    Expanding-window walk-forward HMM regime detector.

    At each refit date T (every ``refit_every`` business days after the first
    ``min_train_days``): fit a StandardScaler and GaussianHMM candidates on data
    strictly before T, select n_states by BIC, and relabel states by the label
    feature's training mean. Between refits each day is scored by predicting on
    the window ending at that day and taking the last state (filtered — the
    Viterbi terminal state depends only on data up to that day). If every HMM
    candidate fails to fit at a refit, the previous model is carried forward and
    the event is recorded.
    """

    def __init__(self, config: Optional[WalkForwardConfig] = None):
        self.config = config or WalkForwardConfig()

    def run(self, data: pd.DataFrame) -> MacroRegimeResult:
        config = self.config
        if data.isna().any().any():
            raise ValueError("Input contains NaN values — apply select_features() first")
        if len(data) <= config.min_train_days:
            raise ValueError(f"Need more than min_train_days={config.min_train_days} rows, got {len(data)}")
        if config.label_feature not in data.columns:
            raise ValueError(f"label_feature '{config.label_feature}' not in input columns")

        values = data.to_numpy(dtype=float)
        dates = data.index
        label_idx = int(data.columns.get_loc(config.label_feature))

        events: List[WalkForwardEvent] = []
        refits: List[RefitRecord] = []
        current: Optional[_FittedRegimeModel] = None

        rows_state: List[int] = []
        rows_raw: List[int] = []
        rows_n_states: List[int] = []
        rows_refit_date: List[pd.Timestamp] = []

        for i in range(config.min_train_days, len(data)):
            if (i - config.min_train_days) % config.refit_every == 0:
                current = self._refit(data, values, dates, i, label_idx, current, refits, events)

            assert current is not None
            window_scaled = current.scaler.transform(values[: i + 1])
            raw_state = int(current.model.predict(window_scaled)[-1])
            rows_state.append(current.relabel_map[raw_state])
            rows_raw.append(raw_state)
            rows_n_states.append(current.n_states)
            rows_refit_date.append(current.refit_date)

        assert current is not None
        states = pd.DataFrame(
            {
                "state": rows_state,
                "raw_state": rows_raw,
                "n_states": rows_n_states,
                "refit_date": rows_refit_date,
            },
            index=dates[config.min_train_days :],
        )
        states.index.name = "date"

        profiles, transition_matrix = self._last_fit_profiles(current)
        return MacroRegimeResult(
            states=states,
            refits=refits,
            events=events,
            state_profiles=profiles,
            transition_matrix=transition_matrix,
            feature_names=list(data.columns),
            label_feature=config.label_feature,
        )

    def _refit(
        self,
        data: pd.DataFrame,
        values: np.ndarray,
        dates: pd.DatetimeIndex,
        i: int,
        label_idx: int,
        current: Optional[_FittedRegimeModel],
        refits: List[RefitRecord],
        events: List[WalkForwardEvent],
    ) -> _FittedRegimeModel:
        """Fit scaler + HMM on data strictly before position ``i``; carry forward on total failure."""
        config = self.config
        refit_date = dates[i]
        train_values = values[:i]
        scaler = StandardScaler().fit(train_values)
        train_scaled = scaler.transform(train_values)

        best_model: Optional[hmm.GaussianHMM] = None
        best_bic = np.inf
        bic_by_n_states: Dict[int, float] = {}
        for n_states in range(config.n_states_range[0], config.n_states_range[1] + 1):
            try:
                model = _fit_gaussian_hmm(train_scaled, n_states, config)
                log_likelihood = model.score(train_scaled)
                if not np.isfinite(log_likelihood):
                    raise ValueError("non-finite log-likelihood")
                bic = -2.0 * log_likelihood + _hmm_n_parameters(model) * np.log(len(train_scaled))
            except Exception as error:  # hmmlearn raises bare Exception subclasses on degenerate fits
                events.append(
                    WalkForwardEvent(date=refit_date, kind="non_convergence", detail=f"n_states={n_states}: {error}")
                )
                continue
            bic_by_n_states[n_states] = float(bic)
            if bic < best_bic:
                best_bic = bic
                best_model = model

        if best_model is None:
            if current is None:
                raise ValueError("All HMM candidates failed at the first refit — cannot start the walk-forward")
            events.append(
                WalkForwardEvent(
                    date=refit_date, kind="refit_failure", detail="all candidates failed; carrying previous model"
                )
            )
            refits.append(
                RefitRecord(
                    refit_date=refit_date,
                    n_states=current.n_states,
                    converged=False,
                    carried_forward=True,
                    bic_by_n_states=bic_by_n_states,
                )
            )
            return current

        converged = bool(best_model.monitor_.converged)
        if not converged:
            events.append(
                WalkForwardEvent(
                    date=refit_date, kind="non_convergence", detail=f"selected n_states={best_model.n_components}"
                )
            )

        train_frame = data.iloc[:i]
        relabel_map, label_means = _relabel_states(best_model, scaler, train_scaled, train_frame, label_idx)
        events.append(WalkForwardEvent(date=refit_date, kind="refit", detail=f"n_states={best_model.n_components}"))
        refits.append(
            RefitRecord(
                refit_date=refit_date,
                n_states=int(best_model.n_components),
                converged=converged,
                carried_forward=False,
                bic_by_n_states=bic_by_n_states,
                label_feature_means=label_means,
            )
        )
        return _FittedRegimeModel(
            model=best_model,
            scaler=scaler,
            relabel_map=relabel_map,
            refit_date=refit_date,
            n_states=int(best_model.n_components),
            train_frame=train_frame,
        )

    def _last_fit_profiles(self, current: _FittedRegimeModel) -> Tuple[List[RegimeStateProfile], pd.DataFrame]:
        """Per-state stats of the last fit's training window in original units, plus the relabeled transition matrix."""
        train_frame = current.train_frame
        train_scaled = current.scaler.transform(train_frame.to_numpy(dtype=float))
        raw_train_states = current.model.predict(train_scaled)
        train_states = np.array([current.relabel_map[int(raw)] for raw in raw_train_states])

        profiles: List[RegimeStateProfile] = []
        for state in range(current.n_states):
            mask = train_states == state
            if mask.any():
                state_frame = train_frame.iloc[mask]
                feature_means = {name: float(state_frame[name].mean()) for name in train_frame.columns}
                feature_stds = {name: float(state_frame[name].std()) for name in train_frame.columns}
                occupancy = float(mask.mean())
                avg_duration = _average_run_length(mask)
            else:
                feature_means = dict.fromkeys(train_frame.columns, float("nan"))
                feature_stds = dict.fromkeys(train_frame.columns, float("nan"))
                occupancy = 0.0
                avg_duration = 0.0
            profiles.append(
                RegimeStateProfile(
                    state=state,
                    occupancy=occupancy,
                    avg_duration=avg_duration,
                    feature_means=feature_means,
                    feature_stds=feature_stds,
                )
            )

        order = sorted(current.relabel_map, key=lambda raw: current.relabel_map[raw])
        permuted = current.model.transmat_[np.ix_(order, order)]
        labels = list(range(current.n_states))
        transition_matrix = pd.DataFrame(permuted, index=labels, columns=labels)
        return profiles, transition_matrix


def _fit_gaussian_hmm(train_scaled: np.ndarray, n_states: int, config: WalkForwardConfig) -> hmm.GaussianHMM:
    """Fit one GaussianHMM candidate with the same sticky initialization as RegimeDetector."""
    model = hmm.GaussianHMM(
        n_components=n_states,
        covariance_type=config.covariance_type,
        n_iter=config.n_iter,
        random_state=config.random_state,
        init_params="mc",
    )
    transmat = 0.8 * np.eye(n_states) + 0.2 / (n_states - 1) * (np.ones((n_states, n_states)) - np.eye(n_states))
    model.startprob_ = np.full(n_states, 1.0 / n_states)
    model.transmat_ = transmat
    model.fit(train_scaled)
    return model


def _hmm_n_parameters(model: hmm.GaussianHMM) -> int:
    """Free-parameter count for BIC (same accounting as RegimeDetector._calculate_n_parameters)."""
    n_states = model.n_components
    n_features = model.means_.shape[1]
    n_trans = n_states * (n_states - 1)
    n_means = n_states * n_features
    if model.covariance_type == "full":
        n_covars = n_states * n_features * (n_features + 1) // 2
    elif model.covariance_type == "diag":
        n_covars = n_states * n_features
    elif model.covariance_type == "spherical":
        n_covars = n_states
    else:  # tied
        n_covars = n_features * (n_features + 1) // 2
    return n_trans + n_means + n_covars


def _relabel_states(
    model: hmm.GaussianHMM,
    scaler: StandardScaler,
    train_scaled: np.ndarray,
    train_frame: pd.DataFrame,
    label_idx: int,
) -> Tuple[Dict[int, int], List[float]]:
    """
    Map raw HMM state indices to stable labels by ascending training-window mean
    of the label feature in original units. States with no training observations
    fall back to the model's state mean, inverse-transformed to original units.
    """
    train_states = model.predict(train_scaled)
    label_values = train_frame.iloc[:, label_idx].to_numpy(dtype=float)
    fallback_means = scaler.mean_[label_idx] + scaler.scale_[label_idx] * model.means_[:, label_idx]

    state_means = []
    for raw_state in range(model.n_components):
        mask = train_states == raw_state
        state_means.append(float(label_values[mask].mean()) if mask.any() else float(fallback_means[raw_state]))

    sorted_raw = np.argsort(state_means, kind="stable")
    relabel_map = {int(raw): position for position, raw in enumerate(sorted_raw)}
    label_means = [state_means[int(raw)] for raw in sorted_raw]
    return relabel_map, label_means


def _average_run_length(mask: np.ndarray) -> float:
    """Average length of consecutive True runs in a boolean array."""
    if not mask.any():
        return 0.0
    padded = np.concatenate(([False], mask, [False]))
    changes = np.flatnonzero(padded[1:] != padded[:-1])
    run_lengths = changes[1::2] - changes[0::2]
    return float(run_lengths.mean())
