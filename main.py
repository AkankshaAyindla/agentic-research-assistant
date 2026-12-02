"""Command-line interface for the agentic research assistant.

Usage:
    python main.py "How do retrieval-augmented generation systems work?"
    python main.py "Your question" --output brief.md --json report.json
    python main.py "Your question" --provider openai   # needs OPENAI_API_KEY
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running as `python main.py` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from research_assistant.orchestrator import run_research  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the CLI."""
    parser = argparse.ArgumentParser(
        description="Multi-agent research assistant (Planner, Researcher, Writer)."
    )
    parser.add_argument("question", help="Research question to investigate.")
    parser.add_argument(
        "--provider",
        default="mock",
        choices=["mock", "openai", "claude"],
        help="LLM provider (default: mock — fully offline, no API key).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Sources retrieved per sub-task (default: 3).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write the markdown draft to this file.",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        help="Write the full report (plan, findings, draft, timings) as JSON.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Print only the draft, no run summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one research job and print / save the results."""
    args = build_parser().parse_args(argv)
    try:
        report = run_research(
            args.question, provider_name=args.provider, top_k=args.top_k
        )
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    draft_text = report.draft.markdown if report.draft else ""
    if args.output:
        args.output.write_text(draft_text, encoding="utf-8")
    if args.json_path:
        args.json_path.write_text(
            json.dumps(report.to_dict(), indent=2), encoding="utf-8"
        )

    if args.quiet:
        print(draft_text)
    else:
        print(draft_text)
        print("\n---")
        print(
            f"Run summary: {len(report.plan)} sub-tasks, "
            f"{report.source_count} source(s), {report.tool_calls} tool call(s), "
            f"{report.draft.word_count if report.draft else 0} words, "
            f"{report.duration_seconds}s, provider={report.provider}"
        )
        if args.output:
            print(f"Draft saved to {args.output}")
        if args.json_path:
            print(f"Report saved to {args.json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
