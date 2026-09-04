"""Portfolio permutation core (Slice 1, PP1-PP3, C4, C5, EC4).

Ground truth for every RED here is a spec scenario
(`specs/portfolio-permutation/spec.md`) or a design decision
(`design.md` §2), never the embedded implementation.
"""

import hashlib

import numpy as np
import pandas as pd
import pytest

from src.core.cache.algo_registry import registered_tokens
from src.preprocessing import MultiMarketOHLC, OHLCData, create_ohlc_data
from src.simulation.monte_carlo_engine import MonteCarloEngine
from src.simulation.permutation_scheme import PermutationScheme

# Approval-test baseline (design §2, C5): sha1 of the batch produced by
# `MonteCarloEngine(use_gpu=False).generate_permutation_batch(<fixture below>,
# n_permutations=5, seed=777)`, CAPTURED FROM THE UNREFACTORED IMPLEMENTATION
# before the index-generation helpers were extracted into pure functions
# (task 1.5). This is the extraction's ground truth: it must be byte-for-byte
# reproducible after the refactor, since the single-asset method keeps its
# current global-`np.random.seed` behavior (C5) unchanged.
#
# Reproduction (JD round 1 fix 3 — verified 2026-09-04, MATCH): the pre-refactor
# implementation lives at commit e83c01d (this Slice's own base commit,
# `openspec/changes/portfolio-scanner-validation/tasks.md` task 1.5's parent) —
#   git show e83c01d:src/simulation/monte_carlo_engine.py > /tmp/base_mce.py
# or check out that commit directly (e.g. `git worktree add <dir> e83c01d`) and,
# from a Python process with THAT tree's `src/` on `sys.path` (so
# `src.simulation.monte_carlo_engine` resolves to the pre-refactor file), run
# exactly the capture snippet below — identical to
# `test_single_asset_batch_byte_identical_to_pre_refactor_baseline` minus the
# final `assert`:
#   import hashlib, numpy as np
#   from src.preprocessing import create_ohlc_data
#   from src.simulation.monte_carlo_engine import MonteCarloEngine
#   # ... _build_single_asset_ohlc() as defined below ...
#   ohlc = _build_single_asset_ohlc()
#   batch = MonteCarloEngine(use_gpu=False).generate_permutation_batch(ohlc, n_permutations=5, seed=777)
#   arr = np.stack([b.data[["Open", "High", "Low", "Close"]].values for b in batch])
#   hashlib.sha1(arr.tobytes()).hexdigest()  # -> "9ab9ba11060b6fcef209d9c28ff1033a1bcb3f1d"
_SINGLE_ASSET_PRE_REFACTOR_DIGEST = "9ab9ba11060b6fcef209d9c28ff1033a1bcb3f1d"


def _build_single_asset_ohlc(seed=42, n_bars=60, symbol="AAA") -> OHLCData:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="D")
    returns = rng.normal(0.0005, 0.01, n_bars)
    closes = 100.0 * np.cumprod(1 + returns)
    opens = closes * np.exp(rng.normal(0, 0.001, n_bars))
    highs = np.maximum(opens, closes) * np.exp(rng.exponential(0.002, n_bars))
    lows = np.minimum(opens, closes) * np.exp(-rng.exponential(0.002, n_bars))
    df = pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes}, index=dates)
    return create_ohlc_data(df, symbol, "1d", log_space=False)


class TestSingleAssetExtractionRegression:
    """C5/design §2: index generation is EXTRACTED into pure helpers; the
    existing single-asset method's output must stay byte-for-byte identical.
    """

    def test_single_asset_batch_byte_identical_to_pre_refactor_baseline(self):
        ohlc = _build_single_asset_ohlc()
        engine = MonteCarloEngine(use_gpu=False)
        batch = engine.generate_permutation_batch(ohlc, n_permutations=5, seed=777)
        arr = np.stack([b.data[["Open", "High", "Low", "Close"]].values for b in batch])
        digest = hashlib.sha1(arr.tobytes()).hexdigest()
        assert digest == _SINGLE_ASSET_PRE_REFACTOR_DIGEST


def _build_universe(symbols, n_bars=60, seed=42) -> MultiMarketOHLC:
    """Deterministic aligned multi-asset universe for permutation tests."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=n_bars, freq="D")
    markets = []
    for symbol in symbols:
        returns = rng.normal(0.0005, 0.01, n_bars)
        closes = 100.0 * np.cumprod(1 + returns)
        opens = closes * np.exp(rng.normal(0, 0.001, n_bars))
        highs = np.maximum(opens, closes) * np.exp(rng.exponential(0.002, n_bars))
        lows = np.minimum(opens, closes) * np.exp(-rng.exponential(0.002, n_bars))
        df = pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes}, index=dates)
        markets.append(create_ohlc_data(df, symbol, "1d", log_space=False))
    return MultiMarketOHLC(markets)


class TestPermutationSchemeEnum:
    """PP1: PermutationScheme is an explicit, defaulted config field."""

    def test_has_exactly_three_members(self):
        assert len(PermutationScheme) == 3
        assert {m.name for m in PermutationScheme} == {
            "TIME_ALIGNED_JOINT",
            "INDEPENDENT_PER_ASSET",
            "CROSS_SECTIONAL_LABELS",
        }

    def test_default_scheme_is_time_aligned_joint_not_inferred(self):
        universe = _build_universe(["AAA", "BBB"])
        engine = MonteCarloEngine(use_gpu=False)

        default_batch = engine.generate_portfolio_permutation_batch(universe, n_permutations=3, seed=123)
        explicit_batch = engine.generate_portfolio_permutation_batch(
            universe, n_permutations=3, scheme=PermutationScheme.TIME_ALIGNED_JOINT, seed=123
        )

        assert default_batch.evidence.scheme is PermutationScheme.TIME_ALIGNED_JOINT
        # Same seed, same scheme, byte-identical shared-index digest — proves the
        # default path and the explicit path run the identical code, not an
        # inferred/guessed alternative.
        assert default_batch.evidence.shared_index_digest == explicit_batch.evidence.shared_index_digest

    def test_cross_sectional_labels_raises_not_implemented(self):
        universe = _build_universe(["AAA", "BBB"])
        engine = MonteCarloEngine(use_gpu=False)

        with pytest.raises(NotImplementedError, match="different null|ranking"):
            engine.generate_portfolio_permutation_batch(
                universe, n_permutations=3, scheme=PermutationScheme.CROSS_SECTIONAL_LABELS, seed=1
            )


def _close_rel_open_source_indices(replicate_market, original_movements) -> np.ndarray:
    """Recover, for one permuted asset, WHICH original bar supplied each
    permuted bar's close-relative-to-open movement — an exact reordering
    (no further arithmetic), so nearest-value matching recovers it exactly.
    """
    opens = replicate_market.data["Open"].values
    closes = replicate_market.data["Close"].values
    permuted_close_rel_open = closes[1:] - opens[1:]
    original_close = original_movements["close"]
    return np.array([np.argmin(np.abs(original_close - v)) for v in permuted_close_rel_open])


class TestTimeAlignedJointSharedDraw:
    """PP2: TIME_ALIGNED_JOINT draws one time index for all assets."""

    def test_all_assets_carry_identical_index_array_per_replicate(self):
        universe = _build_universe(["AAA", "BBB", "CCC"])
        engine = MonteCarloEngine(use_gpu=False)
        original_movements = [m.compute_relative_movements(start_index=0) for m in universe.markets]

        batch = engine.generate_portfolio_permutation_batch(
            universe, n_permutations=4, scheme=PermutationScheme.TIME_ALIGNED_JOINT, seed=99
        )

        assert len(batch.replicates) == 4
        for replicate in batch.replicates:
            # Each asset has DIFFERENT underlying movement magnitudes, so raw
            # permuted values differ across assets even under a shared draw.
            # What must be identical is WHICH original bar supplied each
            # permuted position — the source-index sequence.
            source_index_sequences = [
                _close_rel_open_source_indices(market, original_movements[i])
                for i, market in enumerate(replicate.markets)
            ]
            for other in source_index_sequences[1:]:
                np.testing.assert_array_equal(source_index_sequences[0], other)

    def test_two_independent_fisher_yates_passes_intrabar_and_gap(self):
        """DG10: intrabar and gap are two INDEPENDENT draws, not one array
        reused for both. Reconstructs, purely from log-space output, which
        original bar supplied each permuted bar's close-relative-to-open
        movement vs. its gap movement — under a shared/reused draw these two
        source-index sequences would be IDENTICAL; under independent draws
        they are not.
        """
        universe = _build_universe(["AAA", "BBB"])
        engine = MonteCarloEngine(use_gpu=False)
        original_movements = universe.markets[0].compute_relative_movements(start_index=0)

        batch = engine.generate_portfolio_permutation_batch(
            universe, n_permutations=1, scheme=PermutationScheme.TIME_ALIGNED_JOINT, seed=5
        )
        replicate_market = batch.replicates[0].markets[0]
        opens = replicate_market.data["Open"].values
        closes = replicate_market.data["Close"].values
        permuted_close_rel_open = closes[1:] - opens[1:]
        permuted_gap = opens[1:] - closes[:-1]

        def _source_indices(permuted_values, original_values):
            # Reconstruction is an exact reordering (no further arithmetic on
            # the matched component), so nearest-value matching recovers the
            # exact source index for every permuted bar.
            return np.array([np.argmin(np.abs(original_values - v)) for v in permuted_values])

        close_source_idx = _source_indices(permuted_close_rel_open, original_movements["close"])
        gap_source_idx = _source_indices(permuted_gap, original_movements["gap"])
        assert not np.array_equal(close_source_idx, gap_source_idx)


class TestIndependentPerAsset:
    """PP3: INDEPENDENT_PER_ASSET requires explicit documented opt-in."""

    def test_raises_without_justification(self):
        universe = _build_universe(["AAA", "BBB"])
        engine = MonteCarloEngine(use_gpu=False)

        with pytest.raises(ValueError, match="independence"):
            engine.generate_portfolio_permutation_batch(
                universe, n_permutations=2, scheme=PermutationScheme.INDEPENDENT_PER_ASSET, seed=1
            )

    def test_separate_draw_per_asset_with_justification_copied_onto_result(self):
        universe = _build_universe(["AAA", "BBB", "CCC"])
        engine = MonteCarloEngine(use_gpu=False)
        justification = "assets are traded on unrelated exchanges with no shared session"

        batch = engine.generate_portfolio_permutation_batch(
            universe,
            n_permutations=3,
            scheme=PermutationScheme.INDEPENDENT_PER_ASSET,
            seed=7,
            independent_per_asset_justification=justification,
        )

        assert batch.evidence.opt_in_justification == justification
        replicate = batch.replicates[0]
        close_diffs = [np.diff(market.data["Close"].values) for market in replicate.markets]
        # A separate draw per asset must NOT coincide across all three assets.
        assert not (np.array_equal(close_diffs[0], close_diffs[1]) and np.array_equal(close_diffs[1], close_diffs[2]))


class TestSharedPreserveTrendBlocks:
    """Design §2: shared block size is the max over per-asset optimal_block_length."""

    def test_shared_block_size_is_max_over_per_asset_inputs(self):
        universe = _build_universe(["AAA", "BBB"])
        engine = MonteCarloEngine(use_gpu=False)

        from src.simulation.autocorr_detection import AutocorrelationDetector

        expected_per_asset = [
            AutocorrelationDetector.optimal_block_length(market.compute_relative_movements(start_index=0)["close"])
            for market in universe.markets
        ]

        batch = engine.generate_portfolio_permutation_batch(
            universe,
            n_permutations=2,
            scheme=PermutationScheme.TIME_ALIGNED_JOINT,
            preserve_trend=True,
            seed=11,
        )

        assert batch.evidence.block_size == max(expected_per_asset)
        assert batch.evidence.per_asset_block_lengths == tuple(expected_per_asset)


class TestIndependentPerAssetPreserveTrendEvidence:
    """Design §2 mirrored to `INDEPENDENT_PER_ASSET` (JD round 1 fix 2):
    `_generate_independent_per_asset_batch` computed a per-asset block size
    under `preserve_trend=True` but never recorded it on
    `PortfolioPermutationEvidence`, unlike the joint path (C4/design §2's
    evidence requirement). Unlike `TIME_ALIGNED_JOINT`'s single shared
    `block_size` (a `max` over per-asset inputs), `INDEPENDENT_PER_ASSET` has
    no single shared value — each asset draws its own block size — so
    `evidence.block_size` stays `None` (heterogeneous) while
    `evidence.per_asset_block_lengths` records what each asset actually used.
    """

    def test_per_asset_block_lengths_recorded_for_independent_scheme(self):
        universe = _build_universe(["AAA", "BBB", "CCC"])
        engine = MonteCarloEngine(use_gpu=False)

        from src.simulation.autocorr_detection import AutocorrelationDetector

        expected_per_asset = tuple(
            AutocorrelationDetector.optimal_block_length(market.compute_relative_movements(start_index=0)["close"])
            for market in universe.markets
        )

        batch = engine.generate_portfolio_permutation_batch(
            universe,
            n_permutations=2,
            scheme=PermutationScheme.INDEPENDENT_PER_ASSET,
            preserve_trend=True,
            seed=13,
            independent_per_asset_justification="assets are traded on unrelated exchanges with no shared session",
        )

        assert batch.evidence.per_asset_block_lengths == expected_per_asset
        assert batch.evidence.block_size is None


class TestAlgoTokenRegistration:
    """EC4: the Slice-1 portfolio permutation algo token is registered so a
    persistent-cache fingerprint invalidates when this algorithm changes.
    """

    def test_portfolio_permutation_joint_token_is_registered(self):
        universe = _build_universe(["AAA", "BBB"])
        engine = MonteCarloEngine(use_gpu=False)
        engine.generate_portfolio_permutation_batch(universe, n_permutations=1, seed=1)

        tokens = {token.name: token.version for token in registered_tokens()}
        assert tokens.get("portfolio_permutation_joint") == "v1"


class TestMultiMarketOHLCPromotion:
    """C4: `require_aligned_universe()` names offending symbols and the first
    divergent timestamp, instead of every real run dying inside the
    dataclass's generic "indexes are not aligned" error. `validate_alignment`
    stays the gate for `__post_init__` — unchanged.
    """

    def test_require_aligned_universe_names_symbols_and_first_divergent_timestamp(self):
        universe = _build_universe(["AAA", "BBB"])
        misaligned_bbb = universe.markets[1].slice_by_index(0, len(universe.markets[1]) - 5)

        with pytest.raises(ValueError) as excinfo:
            MultiMarketOHLC.require_aligned_universe([universe.markets[0], misaligned_bbb])

        message = str(excinfo.value)
        assert "AAA" in message
        assert "BBB" in message
        expected_first_divergent = misaligned_bbb.data.index[-1] + pd.Timedelta(days=1)
        assert str(expected_first_divergent.date()) in message

    def test_require_aligned_universe_passes_silently_for_aligned_markets(self):
        universe = _build_universe(["AAA", "BBB", "CCC"])
        # Must not raise.
        MultiMarketOHLC.require_aligned_universe(universe.markets)

    def test_index_n_markets_and_slice_by_index(self):
        universe = _build_universe(["AAA", "BBB", "CCC"], n_bars=60)

        assert universe.n_markets == 3
        pd.testing.assert_index_equal(universe.index, universe.markets[0].data.index)

        sliced = universe.slice_by_index(10, 30)
        assert sliced.n_markets == 3
        assert len(sliced.markets[0]) == 20
        pd.testing.assert_index_equal(sliced.index, universe.index[10:30])
