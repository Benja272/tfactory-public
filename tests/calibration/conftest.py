"""Marker wiring for tests/calibration/.

Every test under this directory carries an explicit ``calibration_fast`` or
``calibration_deep`` marker on the class or test itself — this package is
intentionally excluded from the ``tests/conftest.py`` auto-categorization (see
that file's ``pytest_collection_modifyitems``), so a calibration study is never
silently swept into the ``fast``/``slow`` sets it was not written for.
"""

DEFAULT_SEED = 20260818
