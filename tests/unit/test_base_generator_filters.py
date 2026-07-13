"""
Tests for BaseGenerator's shared Jinja2 filters (percentage/currency/number)
and the "finite" test.

Strict TDD: these guard against leaking raw "-inf"/"nan" text into reports —
non-finite values (NaN, +inf, -inf) and None must all render as "N/A".
"""

import math

from src.visualization.generators.base_generator import BaseGenerator


class TestSharedFilters:
    """Unit tests for the percentage/currency/number Jinja filters."""

    def setup_method(self):
        self.generator = BaseGenerator()
        self.percentage = self.generator.env.filters["percentage"]
        self.currency = self.generator.env.filters["currency"]
        self.number = self.generator.env.filters["number"]

    # ------------------------------------------------------------------
    # None guard (pre-existing behavior, must still hold)
    # ------------------------------------------------------------------

    def test_percentage_none_is_na(self):
        assert self.percentage(None) == "N/A"

    def test_currency_none_is_na(self):
        assert self.currency(None) == "N/A"

    def test_number_none_is_na(self):
        assert self.number(None) == "N/A"

    # ------------------------------------------------------------------
    # Non-finite guard (NaN, +inf, -inf) — the fix under test
    # ------------------------------------------------------------------

    def test_percentage_nan_is_na(self):
        assert self.percentage(float("nan")) == "N/A"

    def test_percentage_pos_inf_is_na(self):
        assert self.percentage(float("inf")) == "N/A"

    def test_percentage_neg_inf_is_na(self):
        assert self.percentage(float("-inf")) == "N/A"

    def test_currency_nan_is_na(self):
        assert self.currency(float("nan")) == "N/A"

    def test_currency_neg_inf_is_na(self):
        assert self.currency(float("-inf")) == "N/A"

    def test_number_nan_is_na(self):
        assert self.number(float("nan")) == "N/A"

    def test_number_neg_inf_is_na(self):
        assert self.number(float("-inf")) == "N/A"

    # ------------------------------------------------------------------
    # Normal values still format correctly
    # ------------------------------------------------------------------

    def test_percentage_normal_value(self):
        assert self.percentage(0.1523) == "15.23%"

    def test_currency_normal_value(self):
        assert self.currency(15234.5) == "$15,234.50"

    def test_number_normal_value(self):
        assert self.number(3.14159) == "3.14"

    def test_percentage_zero_is_not_na(self):
        """Zero is finite — must not be treated as non-computable."""
        assert self.percentage(0.0) == "0.00%"


class TestFiniteJinjaTest:
    """Unit tests for the shared 'finite' Jinja test used in raw format() calls."""

    def setup_method(self):
        self.generator = BaseGenerator()
        self.is_finite = self.generator.env.tests["finite"]

    def test_finite_true_for_normal_float(self):
        assert self.is_finite(1.2345) is True

    def test_finite_true_for_zero(self):
        assert self.is_finite(0.0) is True

    def test_finite_false_for_none(self):
        assert self.is_finite(None) is False

    def test_finite_false_for_nan(self):
        assert self.is_finite(float("nan")) is False

    def test_finite_false_for_pos_inf(self):
        assert self.is_finite(float("inf")) is False

    def test_finite_false_for_neg_inf(self):
        assert self.is_finite(float("-inf")) is False

    def test_finite_true_for_int(self):
        assert self.is_finite(42) is True

    def test_template_renders_na_for_non_finite_raw_format(self):
        """End-to-end: a template using the 'finite' test to guard a raw
        '%.4f'|format() call renders N/A instead of raising or leaking '-inf'."""
        template = self.generator.env.from_string(
            "{% if value is finite %}{{ '%.4f'|format(value) }}{% else %}N/A{% endif %}"
        )
        assert template.render(value=float("-inf")) == "N/A"
        assert template.render(value=math.nan) == "N/A"
        assert template.render(value=1.5) == "1.5000"
