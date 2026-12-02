"""Tests for the mock search tool."""

from research_assistant.mock_search import MockSearchTool


def test_search_returns_ranked_sources(search_tool: MockSearchTool) -> None:
    """A relevant query returns sources with positive scores, best first."""
    results = search_tool.search("retrieval augmented generation grounding", top_k=3)
    assert results
    assert results[0].id == "doc-01"
    assert all(result.score > 0 for result in results)
    scores = [result.score for result in results]
    assert scores == sorted(scores, reverse=True)


def test_search_respects_top_k(search_tool: MockSearchTool) -> None:
    """top_k limits the number of returned sources."""
    results = search_tool.search("agent research retrieval", top_k=2)
    assert len(results) == 2


def test_search_unrelated_query_returns_nothing(search_tool: MockSearchTool) -> None:
    """A query with no token overlap returns an empty list, not noise."""
    assert search_tool.search("quantum baking sourdough", top_k=3) == []


def test_search_empty_query_returns_nothing(search_tool: MockSearchTool) -> None:
    """An empty or stopword-only query returns nothing."""
    assert search_tool.search("", top_k=3) == []
    assert search_tool.search("how do the", top_k=3) == []
