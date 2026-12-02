"""Shared data models for the agentic research assistant.

All models are plain dataclasses so the pipeline stays easy to inspect,
serialise to JSON, and test without any framework dependency.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone


def _utcnow_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class SubTask:
    """One decomposed piece of a research question, owned by the Planner."""

    id: str
    question: str
    focus: str
    search_query: str = ""
    status: str = "pending"  # pending | done | failed


@dataclass
class Source:
    """A single retrieved document from the (mock) search tool."""

    id: str
    title: str
    url: str
    snippet: str
    score: float
    query: str


@dataclass
class Finding:
    """What the Researcher learned about one sub-task, with its sources."""

    subtask_id: str
    summary: str
    sources: list[Source] = field(default_factory=list)


@dataclass
class Draft:
    """The Writer's output: markdown text plus the sources it cites."""

    markdown: str
    cited_source_ids: list[str] = field(default_factory=list)

    @property
    def word_count(self) -> int:
        """Number of whitespace-separated words in the draft."""
        return len(self.markdown.split())


@dataclass
class ResearchReport:
    """The complete, serialisable result of one research run."""

    question: str
    plan: list[SubTask] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)
    draft: Draft | None = None
    started_at: str = field(default_factory=_utcnow_iso)
    finished_at: str = ""
    duration_seconds: float = 0.0
    tool_calls: int = 0
    provider: str = "mock"

    @property
    def source_count(self) -> int:
        """Total number of distinct sources across all findings."""
        seen: set[str] = set()
        for finding in self.findings:
            for source in finding.sources:
                seen.add(source.id)
        return len(seen)

    def to_dict(self) -> dict:
        """Serialise the report to plain JSON-friendly data."""
        data = asdict(self)
        data["source_count"] = self.source_count
        if self.draft is not None:
            data["word_count"] = self.draft.word_count
        return data
