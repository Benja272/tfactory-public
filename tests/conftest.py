"""Pytest configuration: automatic test categorization by marker.

Markers are registered in pytest.ini. Categorization rules:
- ``integration``: auto-applied to every test under ``tests/integration/``.
- ``fast``: auto-applied to unit tests NOT explicitly marked ``slow`` or ``network``.
- ``slow`` / ``network``: applied explicitly via ``@pytest.mark.<name>`` on the test or class.

Run subsets:
    pytest -m fast                                # quick set (pre-commit)
    pytest -m "slow or integration or network"    # heavy set (pre-push / CI)
"""

import pytest


def pytest_collection_modifyitems(config, items):
    """Tag collected tests so they can be selected with ``-m``."""
    for item in items:
        parts = item.path.parts
        if "integration" in parts:
            item.add_marker(pytest.mark.integration)
        elif "unit" in parts:
            if not item.get_closest_marker("slow") and not item.get_closest_marker("network"):
                item.add_marker(pytest.mark.fast)
