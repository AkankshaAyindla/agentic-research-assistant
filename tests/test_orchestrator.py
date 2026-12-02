"""Tests for the orchestrator and the end-to-end run."""

from research_assistant.mock_search import MockSearchTool
from research_assistant.orchestrator import Orchestrator, run_research
from research_assistant.providers import MockProvider, get_provider


def test_full_run_end_to_end() -> None:
    """A full run produces a plan, findings, a cited draft and timings."""
    report = run_research("How do retrieval-augmented generation systems work?")
    assert len(report.plan) == 4
    assert len(report.findings) == 4
    assert report.draft is not None
    assert report.draft.word_count > 100
    assert report.source_count > 0
    assert report.tool_calls >= 4  # at least one search per sub-task
    assert report.duration_seconds >= 0
    assert report.provider == "mock"
    assert report.finished_at >= report.started_at


def test_run_is_deterministic() -> None:
    """Two runs of the same question produce identical drafts."""
    first = run_research("How do multi-agent systems work?")
    second = run_research("How do multi-agent systems work?")
    assert first.draft.markdown == second.draft.markdown
    assert first.source_count == second.source_count


def test_orchestrator_logs_node_transitions() -> None:
    """The run log records plan, research, write and done nodes in order."""
    orchestrator = Orchestrator(
        provider=MockProvider(), search_tool=MockSearchTool()
    )
    orchestrator.run("What are agentic research assistants?")
    nodes = [entry.node for entry in orchestrator.log]
    assert nodes[0] == "plan"
    assert "research" in nodes
    assert "write" in nodes
    assert nodes[-1] == "done"


def test_report_serialises_to_json() -> None:
    """to_dict() output is JSON-friendly and carries the measured counts."""
    import json

    report = run_research("How do RAG systems work?")
    data = json.loads(json.dumps(report.to_dict()))
    assert data["question"] == "How do RAG systems work?"
    assert data["source_count"] == report.source_count
    assert data["word_count"] == report.draft.word_count


def test_get_provider_rejects_unknown_name() -> None:
    """An unknown provider name fails fast with a clear message."""
    import pytest

    with pytest.raises(ValueError, match="Unknown provider"):
        get_provider("not-a-provider")


def test_real_providers_fail_without_keys(monkeypatch) -> None:
    """OpenAI/Claude providers refuse to build when no key is set."""
    import pytest

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        get_provider("openai")
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        get_provider("claude")
