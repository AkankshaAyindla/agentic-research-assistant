"""Tests for the Planner, Researcher and Writer agents."""

import pytest

from research_assistant.agents import PlannerAgent, ResearcherAgent, WriterAgent
from research_assistant.models import Finding, SubTask
from research_assistant.mock_search import MockSearchTool
from research_assistant.providers import MockProvider


def test_planner_decomposes_into_four_subtasks(provider: MockProvider) -> None:
    """The planner always produces the four fixed focuses."""
    plan = PlannerAgent(provider).plan("How do RAG systems work?")
    assert [task.focus for task in plan] == [
        "background",
        "mechanism",
        "trade-offs",
        "practice",
    ]
    assert all(task.status == "pending" for task in plan)
    assert len({task.id for task in plan}) == 4


def test_planner_rejects_empty_question(provider: MockProvider) -> None:
    """An empty question is a caller error, not a silent empty plan."""
    with pytest.raises(ValueError):
        PlannerAgent(provider).plan("   ")


def test_researcher_returns_finding_with_sources(
    provider: MockProvider, search_tool: MockSearchTool
) -> None:
    """Research returns a finding, sources, and exactly one tool call."""
    researcher = ResearcherAgent(provider, search_tool, top_k=3)
    subtask = SubTask(id="task-1", question="retrieval augmented generation", focus="background")
    finding, calls = researcher.research(subtask)
    assert calls == 1
    assert finding.subtask_id == "task-1"
    assert finding.sources
    assert finding.summary
    assert subtask.status == "done"


def test_researcher_handles_no_sources(
    provider: MockProvider, search_tool: MockSearchTool
) -> None:
    """With no matching documents the finding says so explicitly."""
    researcher = ResearcherAgent(provider, search_tool, top_k=3)
    subtask = SubTask(id="task-9", question="quantum baking sourdough", focus="background")
    finding, _ = researcher.research(subtask)
    assert finding.sources == []
    assert "No sources" in finding.summary


def test_writer_cites_every_source(provider: MockProvider) -> None:
    """The draft cites each source ID and lists them in a Sources section."""
    findings = [
        Finding(
            subtask_id="task-1",
            summary="RAG grounds answers in retrieved passages.",
            sources=[
                MockSearchTool().search("retrieval augmented generation", top_k=1)[0]
            ],
        ),
        Finding(subtask_id="task-2", summary="", sources=[]),
    ]
    draft = WriterAgent(provider).write("How do RAG systems work?", findings)
    assert "[doc-01]" in draft.markdown
    assert "## Sources" in draft.markdown
    assert "No sources found" in draft.markdown
    assert draft.cited_source_ids == ["doc-01"]
    assert draft.word_count > 0
