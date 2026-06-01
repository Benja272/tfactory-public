"""
Tests for signal_conversion.py — interpreter truth table and utility behaviour.

Tests are written first (TDD). They will fail until signal_conversion.py is implemented.
"""

import numpy as np
import pandas as pd

from src.core.signal_conversion import SignalCode, events_to_positions


class TestSignalCodeEnum:
    """SignalCode IntEnum must expose the four canonical values."""

    def test_go_long_is_1(self):
        assert int(SignalCode.GO_LONG) == 1

    def test_go_short_is_minus_1(self):
        assert int(SignalCode.GO_SHORT) == -1

    def test_close_is_2(self):
        assert int(SignalCode.CLOSE) == 2

    def test_no_action_is_0(self):
        assert int(SignalCode.NO_ACTION) == 0

    def test_is_int_enum(self):
        """Must be an IntEnum so it compares equal to plain ints."""
        assert SignalCode.GO_LONG == 1
        assert SignalCode.GO_SHORT == -1
        assert SignalCode.CLOSE == 2
        assert SignalCode.NO_ACTION == 0


class TestEventsToPositionsSeries:
    """Truth-table tests using pd.Series input."""

    def _run(self, codes, allow_long=True, allow_short=False):
        """Helper: run interpreter on a list of SignalCode ints, return list of positions."""
        idx = pd.RangeIndex(len(codes))
        signals = pd.Series(codes, index=idx, dtype=int)
        result = events_to_positions(signals, allow_long=allow_long, allow_short=allow_short)
        assert isinstance(result, pd.Series), "Must return pd.Series for Series input"
        assert list(result.index) == list(idx), "Index must be preserved"
        assert result.dtype == int or np.issubdtype(result.dtype, np.integer), "dtype must be integer"
        return result.tolist()

    # --- GO_LONG from flat ---

    def test_go_long_from_flat_allow_long(self):
        positions = self._run([SignalCode.GO_LONG], allow_long=True)
        assert positions == [1]

    def test_go_long_from_flat_deny_long(self):
        """When allow_long=False, GO_LONG is ignored → stays flat."""
        positions = self._run([SignalCode.GO_LONG], allow_long=False)
        assert positions == [0]

    # --- GO_SHORT from flat ---

    def test_go_short_from_flat_allow_short(self):
        positions = self._run([SignalCode.GO_SHORT], allow_long=True, allow_short=True)
        assert positions == [-1]

    def test_go_short_from_flat_deny_short(self):
        """When allow_short=False, GO_SHORT from flat → stays flat (not an error)."""
        positions = self._run([SignalCode.GO_SHORT], allow_long=True, allow_short=False)
        assert positions == [0]

    # --- GO_SHORT when currently long ---

    def test_go_short_when_long_allow_short_reverses(self):
        """GO_LONG then GO_SHORT with allow_short=True → reverse to short."""
        positions = self._run(
            [SignalCode.GO_LONG, SignalCode.GO_SHORT],
            allow_long=True,
            allow_short=True,
        )
        assert positions == [1, -1]

    def test_go_short_when_long_deny_short_closes(self):
        """GO_LONG then GO_SHORT with allow_short=False → close to flat (not reverse)."""
        positions = self._run(
            [SignalCode.GO_LONG, SignalCode.GO_SHORT],
            allow_long=True,
            allow_short=False,
        )
        assert positions == [1, 0]

    # --- GO_LONG when currently short ---

    def test_go_long_when_short_allow_long_reverses(self):
        """GO_SHORT then GO_LONG with allow_long=True → reverse to long."""
        positions = self._run(
            [SignalCode.GO_SHORT, SignalCode.GO_LONG],
            allow_long=True,
            allow_short=True,
        )
        assert positions == [-1, 1]

    def test_go_long_when_short_deny_long_closes(self):
        """GO_SHORT then GO_LONG with allow_long=False → close to flat."""
        positions = self._run(
            [SignalCode.GO_SHORT, SignalCode.GO_LONG],
            allow_long=False,
            allow_short=True,
        )
        assert positions == [-1, 0]

    # --- CLOSE ---

    def test_close_when_long_exits(self):
        positions = self._run(
            [SignalCode.GO_LONG, SignalCode.CLOSE],
            allow_long=True,
            allow_short=False,
        )
        assert positions == [1, 0]

    def test_close_when_short_exits(self):
        positions = self._run(
            [SignalCode.GO_SHORT, SignalCode.CLOSE],
            allow_long=True,
            allow_short=True,
        )
        assert positions == [-1, 0]

    def test_close_when_flat_stays_flat(self):
        positions = self._run([SignalCode.CLOSE], allow_long=True, allow_short=True)
        assert positions == [0]

    def test_close_overrides_allow_short(self):
        """CLOSE exits regardless of allow_short being True."""
        positions = self._run(
            [SignalCode.GO_LONG, SignalCode.CLOSE],
            allow_long=True,
            allow_short=True,
        )
        assert positions == [1, 0]

    # --- NO_ACTION ---

    def test_no_action_holds_flat(self):
        positions = self._run([SignalCode.NO_ACTION, SignalCode.NO_ACTION])
        assert positions == [0, 0]

    def test_no_action_holds_long(self):
        positions = self._run(
            [SignalCode.GO_LONG, SignalCode.NO_ACTION, SignalCode.NO_ACTION],
            allow_long=True,
        )
        assert positions == [1, 1, 1]

    def test_no_action_holds_short(self):
        positions = self._run(
            [SignalCode.GO_SHORT, SignalCode.NO_ACTION, SignalCode.NO_ACTION],
            allow_long=True,
            allow_short=True,
        )
        assert positions == [-1, -1, -1]

    # --- Leading zeros stay flat ---

    def test_leading_no_action_stays_flat(self):
        """A series starting with NO_ACTIONs must remain 0 until a real event."""
        codes = [0, 0, 0, SignalCode.GO_LONG, 0, 0]
        positions = self._run(codes, allow_long=True)
        assert positions == [0, 0, 0, 1, 1, 1]

    # --- Sequence: full life-cycle ---

    def test_full_long_then_close_then_long_again(self):
        codes = [
            SignalCode.GO_LONG,  # 0 → 1
            SignalCode.NO_ACTION,  # hold 1
            SignalCode.CLOSE,  # 1 → 0
            SignalCode.NO_ACTION,  # hold 0
            SignalCode.GO_LONG,  # 0 → 1
        ]
        positions = self._run(codes, allow_long=True)
        assert positions == [1, 1, 0, 0, 1]

    def test_reverse_sequence_long_to_short(self):
        codes = [
            SignalCode.GO_LONG,
            SignalCode.NO_ACTION,
            SignalCode.GO_SHORT,  # reverse: 1 → -1
            SignalCode.NO_ACTION,
        ]
        positions = self._run(codes, allow_long=True, allow_short=True)
        assert positions == [1, 1, -1, -1]

    # --- dtype and index preservation ---

    def test_result_dtype_is_integer(self):
        signals = pd.Series([1, 0, -1], dtype=int)
        result = events_to_positions(signals, allow_long=True, allow_short=True)
        assert np.issubdtype(result.dtype, np.integer)

    def test_result_preserves_datetime_index(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="D")
        signals = pd.Series([1, 0, -1], index=idx, dtype=int)
        result = events_to_positions(signals, allow_long=True, allow_short=True)
        pd.testing.assert_index_equal(result.index, idx)

    def test_result_values_only_in_minus1_0_1(self):
        """Output positions must only contain {-1, 0, 1}."""
        codes = [0, 1, 0, -1, 0, 2, 0, 1, -1, 2]
        signals = pd.Series(codes, dtype=int)
        result = events_to_positions(signals, allow_long=True, allow_short=True)
        assert set(result.unique()).issubset({-1, 0, 1})


class TestEventsToPositionsDataFrame:
    """DataFrame input — multi-column independence."""

    def test_dataframe_input_returns_dataframe(self):
        df = pd.DataFrame(
            {
                "col_a": [1, 0, -1, 0],
                "col_b": [0, 1, 0, 2],
            },
            dtype=int,
        )
        result = events_to_positions(df, allow_long=True, allow_short=True)
        assert isinstance(result, pd.DataFrame)

    def test_dataframe_columns_are_independent(self):
        """Column A and column B must not bleed state into each other."""
        df = pd.DataFrame(
            {
                "col_a": [SignalCode.GO_LONG, SignalCode.NO_ACTION, SignalCode.CLOSE],
                "col_b": [SignalCode.NO_ACTION, SignalCode.GO_SHORT, SignalCode.NO_ACTION],
            },
            dtype=int,
        )
        result = events_to_positions(df, allow_long=True, allow_short=True)

        # col_a: flat → long → long → closed
        assert list(result["col_a"]) == [1, 1, 0]
        # col_b: flat → flat → short → short
        assert list(result["col_b"]) == [0, -1, -1]

    def test_dataframe_index_preserved(self):
        idx = pd.date_range("2024-01-01", periods=3, freq="D")
        df = pd.DataFrame({"s0": [1, 0, -1]}, index=idx, dtype=int)
        result = events_to_positions(df, allow_long=True, allow_short=True)
        pd.testing.assert_index_equal(result.index, idx)

    def test_dataframe_columns_preserved(self):
        df = pd.DataFrame({"alpha": [1, 0], "beta": [-1, 0]}, dtype=int)
        result = events_to_positions(df, allow_long=True, allow_short=True)
        assert list(result.columns) == ["alpha", "beta"]

    def test_dataframe_dtype_is_integer(self):
        df = pd.DataFrame({"s": [1, 0, 2]}, dtype=int)
        result = events_to_positions(df, allow_long=True, allow_short=True)
        for col in result.columns:
            assert np.issubdtype(result[col].dtype, np.integer)

    def test_dataframe_values_only_in_minus1_0_1(self):
        df = pd.DataFrame(
            {
                "s0": [1, 0, 2, -1],
                "s1": [-1, 0, 1, 2],
            },
            dtype=int,
        )
        result = events_to_positions(df, allow_long=True, allow_short=True)
        unique_vals = set(result.values.flatten().tolist())
        assert unique_vals.issubset({-1, 0, 1})

    def test_single_column_dataframe(self):
        df = pd.DataFrame({"s": [1, 0, 0, -1]}, dtype=int)
        result = events_to_positions(df, allow_long=True, allow_short=True)
        assert isinstance(result, pd.DataFrame)
        assert list(result["s"]) == [1, 1, 1, -1]
