"""Generate docs/architecture.svg with matplotlib (no external assets)."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.svg"

# (x, y, w, h, title, subtitle, colour)
BOXES = [
    (0.5, 7.6, 3.4, 1.2, "CLI  (main.py)", "question · --provider · --output", "#e8eef7"),
    (5.6, 7.6, 3.4, 1.2, "Orchestrator", "state machine · plan → research → write", "#e3f2e8"),
    (0.5, 5.2, 3.4, 1.2, "PlannerAgent", "decomposes into 4 sub-tasks", "#fdf3dd"),
    (5.6, 5.2, 3.4, 1.2, "ResearcherAgent", "1 search call per sub-task", "#fdf3dd"),
    (0.5, 2.8, 3.4, 1.2, "WriterAgent", "cited markdown draft", "#fdf3dd"),
    (5.6, 2.8, 3.4, 1.2, "MockSearchTool", "synthetic corpus · token overlap", "#f3e8f7"),
    (0.5, 0.4, 3.4, 1.2, "ResearchReport", "plan · findings · draft · timings", "#e8eef7"),
    (5.6, 0.4, 3.4, 1.2, "LLM provider", "Mock (offline) · OpenAI · Claude", "#f3e8f7"),
]

# (from-box index, to-box index, label)
ARROWS = [
    (0, 1, "run(question)"),
    (1, 2, "plan"),
    (1, 3, "research"),
    (1, 4, "write"),
    (3, 5, "search(query)"),
    (2, 7, "complete()"),
    (3, 7, "complete()"),
    (4, 7, "complete()"),
    (4, 6, "draft"),
    (1, 6, "report"),
]


def _centre(box):
    x, y, w, h, *_ = box
    return x + w / 2, y + h / 2


def main() -> None:
    fig, ax = plt.subplots(figsize=(10, 9.5))
    ax.set_xlim(0, 9.5)
    ax.set_ylim(0, 9.4)
    ax.axis("off")
    ax.set_title(
        "agentic-research-assistant — architecture",
        fontsize=15, fontweight="bold", pad=18,
    )
    for i, (x, y, w, h, title, subtitle, colour) in enumerate(BOXES):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=colour, edgecolor="#444444", linewidth=1.2,
        ))
        cx, cy = _centre(BOXES[i])
        ax.text(cx, cy + 0.22, title, ha="center", va="center",
                fontsize=11, fontweight="bold")
        ax.text(cx, cy - 0.28, subtitle, ha="center", va="center", fontsize=8.5)
    for src, dst, label in ARROWS:
        x1, y1 = _centre(BOXES[src])
        x2, y2 = _centre(BOXES[dst])
        ax.add_patch(FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=14,
            color="#555555", linewidth=1.2, shrinkA=14, shrinkB=14,
            connectionstyle="arc3,rad=0.08",
        ))
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.18, label,
                ha="center", va="center", fontsize=8, color="#555555",
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.text(
        4.75, 9.25,
        "Shared state (ResearchReport) flows through every node — the LangGraph / CrewAI pattern,\n"
        "implemented as a plain Python state machine with no framework dependency.",
        ha="center", va="center", fontsize=8.5, style="italic", color="#555555",
    )
    fig.savefig(OUT, format="svg", bbox_inches="tight")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
