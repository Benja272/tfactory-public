"""
Unit tests for ValidationLogger.log_result warning styling.

Bug: log_result only supports a binary passed=True/False checkmark (or no
marker at all when passed=None). Layer 1 uses this to report the best
optimization metric with a hardcoded `passed=True`, even when the value is
non-finite (-inf, meaning every parameter set was filtered by the min-trades
gate) -- producing a dishonest "Best sharpe_ratio: -inf (PASSED)" log line.
log_result needs an explicit warning path so callers can report a
"not measurable" state without claiming PASSED or FAILED.
"""

from src.validation_logger import ValidationLogger, ValidationLoggerConfig


class TestLogResultWarningStyle:
    def _make_logger(self):
        config = ValidationLoggerConfig(console_output=False, file_output=False)
        return ValidationLogger(config)

    def test_warning_true_does_not_show_passed_or_failed_marker(self, capsys):
        logger = self._make_logger()
        logger.config.console_output = True
        logger.log_result(
            "Best sharpe_ratio", "not measurable (all 12 param sets below min-trades threshold 20)", warning=True
        )

        captured = capsys.readouterr()
        assert "PASSED" not in captured.out
        assert "FAILED" not in captured.out

    def test_warning_true_message_is_printed(self, capsys):
        logger = self._make_logger()
        logger.config.console_output = True
        logger.log_result(
            "Best sharpe_ratio", "not measurable (all 12 param sets below min-trades threshold 20)", warning=True
        )

        captured = capsys.readouterr()
        assert "Best sharpe_ratio" in captured.out
        assert "not measurable" in captured.out

    def test_warning_false_with_passed_true_is_backward_compatible(self, capsys):
        logger = self._make_logger()
        logger.config.console_output = True
        logger.log_result("Best sharpe_ratio", 1.25, True)

        captured = capsys.readouterr()
        assert "PASSED" in captured.out

    def test_warning_false_with_passed_false_is_backward_compatible(self, capsys):
        logger = self._make_logger()
        logger.config.console_output = True
        logger.log_result("Layer 1", "boom", False)

        captured = capsys.readouterr()
        assert "FAILED" in captured.out

    def test_warning_true_takes_precedence_over_passed(self, capsys):
        """If a caller passes both, warning must win -- no false PASSED claim."""
        logger = self._make_logger()
        logger.config.console_output = True
        logger.log_result("Best sharpe_ratio", "not measurable", passed=True, warning=True)

        captured = capsys.readouterr()
        assert "PASSED" not in captured.out
