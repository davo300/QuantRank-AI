"""Smoke tests for the installed distribution."""

from importlib.metadata import distribution

import quantrank_ai


def test_public_package_imports() -> None:
    """Import the public package using its installed name."""
    assert quantrank_ai.__name__ == "quantrank_ai"


def test_distribution_declares_python_support() -> None:
    """Verify that installed metadata carries the minimum Python version."""
    assert distribution("quantrank-ai").metadata["Requires-Python"] == ">=3.12"
