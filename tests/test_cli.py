"""Tests for the CLI (in-process, no subprocess needed)."""

import json
from pathlib import Path

import pytest

from main import build_parser, main


def test_cli_writes_markdown_and_json(tmp_path: Path) -> None:
    """--output and --json write the draft and the full report."""
    output = tmp_path / "brief.md"
    report_json = tmp_path / "report.json"
    code = main(
        [
            "How do retrieval-augmented generation systems work?",
            "--output",
            str(output),
            "--json",
            str(report_json),
        ]
    )
    assert code == 0
    assert "Research brief" in output.read_text(encoding="utf-8")
    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["provider"] == "mock"
    assert len(data["plan"]) == 4
    assert data["source_count"] > 0


def test_cli_quiet_prints_only_draft(capsys: pytest.CaptureFixture[str]) -> None:
    """--quiet prints the draft without the run summary."""
    code = main(["How do RAG systems work?", "--quiet"])
    assert code == 0
    captured = capsys.readouterr()
    assert "Research brief" in captured.out
    assert "Run summary" not in captured.out


def test_cli_rejects_unknown_provider() -> None:
    """An invalid --provider choice is a parser error (exit code 2)."""
    with pytest.raises(SystemExit) as excinfo:
        build_parser().parse_args(["Some question", "--provider", "nope"])
    assert excinfo.value.code == 2
