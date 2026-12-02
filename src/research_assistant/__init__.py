"""Agentic research assistant: Planner, Researcher and Writer agents.

The public API of the package lives here so callers can do::

    from research_assistant import run_research
    report = run_research("How do retrieval-augmented generation systems work?")
"""

from research_assistant.models import (
    Draft,
    Finding,
    ResearchReport,
    Source,
    SubTask,
)
from research_assistant.orchestrator import Orchestrator, run_research

__all__ = [
    "Draft",
    "Finding",
    "Orchestrator",
    "ResearchReport",
    "Source",
    "SubTask",
    "run_research",
]

__version__ = "0.1.0"
