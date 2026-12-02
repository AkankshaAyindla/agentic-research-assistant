"""Shared fixtures for the test suite."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from research_assistant.mock_search import MockSearchTool  # noqa: E402
from research_assistant.providers import MockProvider  # noqa: E402


@pytest.fixture()
def provider() -> MockProvider:
    """Deterministic offline provider for every test."""
    return MockProvider()


@pytest.fixture()
def search_tool() -> MockSearchTool:
    """Mock search tool over the bundled synthetic corpus."""
    return MockSearchTool()
