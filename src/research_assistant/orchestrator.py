"""Orchestrator: runs Planner -> Researcher -> Writer as a small state machine.

The design deliberately mirrors LangGraph / CrewAI patterns without
depending on either framework:

- a shared ``state`` dict flows through the run (LangGraph's state),
- each stage is a named node function (``plan``, ``research``, ``write``),
- edges are explicit: plan -> research -> write -> done, with a
  ``review`` edge that re-runs research if a sub-task came back empty,
- every transition is logged so a run can be replayed and audited.

Swapping this for LangGraph later means mapping each node function to a
graph node and the ``state`` dict to a ``TypedDict`` — the agent code
itself does not change.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

from research_assistant.agents import PlannerAgent, ResearcherAgent, WriterAgent
from research_assistant.mock_search import MockSearchTool
from research_assistant.models import ResearchReport
from research_assistant.providers import LLMProvider, get_provider


@dataclass
class RunLog:
    """One node transition, for auditability and debugging."""

    node: str
    detail: str


@dataclass
class Orchestrator:
    """Runs a full research job end to end."""

    provider: LLMProvider
    search_tool: MockSearchTool
    top_k: int = 3
    max_retries: int = 1
    log: list[RunLog] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Build the three agents from the shared provider and tools."""
        self.planner = PlannerAgent(self.provider)
        self.researcher = ResearcherAgent(
            self.provider, self.search_tool, top_k=self.top_k
        )
        self.writer = WriterAgent(self.provider)

    def _log(self, node: str, detail: str) -> None:
        """Record a node transition."""
        self.log.append(RunLog(node=node, detail=detail))

    def run(self, question: str) -> ResearchReport:
        """Execute plan -> research -> (review) -> write and return the report.

        The review edge: if any sub-task retrieved zero sources, research
        is retried once for that sub-task with a broader query (the
        sub-task focus word on its own) before the draft is written.
        """
        started = time.monotonic()
        report = ResearchReport(question=question, provider=self.provider.name)

        # Node: plan
        plan = self.planner.plan(question)
        report.plan = plan
        self._log("plan", f"decomposed into {len(plan)} sub-tasks")

        # Node: research
        tool_calls = 0
        for subtask in plan:
            finding, calls = self.researcher.research(subtask)
            tool_calls += calls
            report.findings.append(finding)
            self._log(
                "research",
                f"{subtask.id}: {len(finding.sources)} source(s) retrieved",
            )

        # Edge: review — one retry for empty sub-tasks, broader query.
        for attempt in range(self.max_retries):
            empty = [
                finding
                for finding in report.findings
                if not finding.sources
            ]
            if not empty:
                break
            self._log("review", f"retry {attempt + 1}: {len(empty)} empty sub-task(s)")
            for finding in empty:
                subtask = next(
                    task for task in plan if task.id == finding.subtask_id
                )
                retry = self.search_tool.search(subtask.focus, top_k=self.top_k)
                tool_calls += 1
                if retry:
                    finding.sources = retry
                    finding.summary = self.provider.complete(
                        "SUMMARISE:\n" + subtask.question + "\n"
                        + "\n".join(source.snippet for source in retry)
                    )
                    self._log(
                        "research",
                        f"{subtask.id} (retry): {len(retry)} source(s) retrieved",
                    )

        # Node: write
        report.draft = self.writer.write(question, report.findings)
        self._log(
            "write",
            f"draft written: {report.draft.word_count} words, "
            f"{len(report.draft.cited_source_ids)} source(s) cited",
        )

        report.tool_calls = tool_calls
        report.duration_seconds = round(time.monotonic() - started, 3)
        report.finished_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._log("done", f"run finished in {report.duration_seconds}s")
        return report


def run_research(
    question: str,
    provider_name: str = "mock",
    top_k: int = 3,
) -> ResearchReport:
    """Convenience entry point: build the default stack and run one question."""
    orchestrator = Orchestrator(
        provider=get_provider(provider_name),
        search_tool=MockSearchTool(),
        top_k=top_k,
    )
    return orchestrator.run(question)
