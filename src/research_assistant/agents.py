"""The three agents: Planner, Researcher, Writer.

Each agent is a small class with one job and a provider it can call.
With the mock provider the behaviour is rule-based and deterministic;
with a real provider the same prompts are sent to the model, so the
architecture is unchanged when a key is added.
"""

from __future__ import annotations

from research_assistant.models import Draft, Finding, Source, SubTask
from research_assistant.mock_search import MockSearchTool, _tokens
from research_assistant.providers import LLMProvider

# Fixed decomposition focuses. A real system would let the LLM choose
# these; the mock provider answers from this template so runs stay
# deterministic and the decomposition is always inspectable.
# Each focus carries search terms so the four sub-tasks retrieve
# different evidence instead of all hitting the same top documents.
_FOCUSES = [
    ("background", "What is the background and key definitions?",
     "definition background overview what is"),
    ("mechanism", "How does it work, step by step?",
     "how works steps mechanism pipeline process"),
    ("trade-offs", "What are the trade-offs, costs and limitations?",
     "trade-offs limitations costs challenges drawbacks"),
    ("practice", "How is it used in practice, and how is it evaluated?",
     "evaluation practice use cases applications"),
]


class PlannerAgent:
    """Decomposes a research question into focused sub-tasks."""

    def __init__(self, provider: LLMProvider) -> None:
        """Store the provider used for the planning call."""
        self.provider = provider

    def plan(self, question: str) -> list[SubTask]:
        """Return four sub-tasks covering background, mechanism, trade-offs and practice.

        Raises:
            ValueError: if ``question`` is empty.
        """
        if not question.strip():
            raise ValueError("Research question must not be empty.")
        # The provider call is kept so a real LLM can replace the template;
        # the decomposition itself is fixed for reproducibility.
        self.provider.complete(f"PLAN: {question.strip()}")
        content_words = " ".join(sorted(_tokens(question.strip())))
        return [
            SubTask(
                id=f"task-{i + 1}",
                question=f"{focus_question} (in the context of: {question.strip()})",
                focus=focus,
                search_query=f"{search_terms} {content_words}".strip(),
            )
            for i, (focus, focus_question, search_terms) in enumerate(_FOCUSES)
        ]


class ResearcherAgent:
    """Gathers evidence for each sub-task via the search tool."""

    def __init__(
        self,
        provider: LLMProvider,
        search_tool: MockSearchTool,
        top_k: int = 3,
    ) -> None:
        """Store the provider, search tool and results per sub-task."""
        self.provider = provider
        self.search_tool = search_tool
        self.top_k = top_k

    def research(self, subtask: SubTask) -> tuple[Finding, int]:
        """Search for ``subtask`` and summarise what was found.

        Returns:
            A ``(finding, tool_calls)`` pair; ``tool_calls`` is 1 per
            sub-task (one search call), so the count is auditable.
        """
        sources: list[Source] = self.search_tool.search(
            subtask.search_query or subtask.question, top_k=self.top_k
        )
        if sources:
            prompt = "SUMMARISE:\n" + subtask.question + "\n" + "\n".join(
                source.snippet for source in sources
            )
            summary = self.provider.complete(prompt)
        else:
            summary = (
                "No sources retrieved for this sub-task; "
                "nothing is claimed here."
            )
        subtask.status = "done"
        return Finding(subtask_id=subtask.id, summary=summary, sources=sources), 1


class WriterAgent:
    """Synthesises findings into a cited markdown draft."""

    def __init__(self, provider: LLMProvider) -> None:
        """Store the provider used for the drafting call."""
        self.provider = provider

    def write(self, question: str, findings: list[Finding]) -> Draft:
        """Build a markdown report from ``findings``.

        Every section cites the sources it draws on by their IDs, and a
        Sources section lists them all. Sub-tasks with no sources get an
        explicit "no sources found" line instead of invented claims.
        """
        lines: list[str] = [f"# Research brief: {question}", ""]
        cited: list[str] = []
        for finding in findings:
            lines.append(f"## {finding.subtask_id}")
            lines.append("")
            if finding.sources:
                lines.append(finding.summary)
                lines.append("")
                for source in finding.sources:
                    lines.append(f"- [{source.id}] {source.title} ({source.url})")
                    cited.append(source.id)
            else:
                lines.append("_No sources found for this sub-task._")
            lines.append("")
        lines.append("## Sources")
        lines.append("")
        seen: set[str] = set()
        for finding in findings:
            for source in finding.sources:
                if source.id not in seen:
                    seen.add(source.id)
                    lines.append(
                        f"- [{source.id}] {source.title} — {source.url}"
                    )
        lines.append("")
        lines.append(
            "_Draft generated from a synthetic demo corpus; "
            "verify every claim against the cited sources before reuse._"
        )
        markdown = "\n".join(lines)
        # Provider call kept for parity with a real-LLM setup; the mock
        # provider returns the text unchanged.
        markdown = self.provider.complete(f"DRAFT: {markdown}")
        return Draft(markdown=markdown, cited_source_ids=sorted(set(cited)))
