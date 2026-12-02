# agentic-research-assistant

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

**Multi-agent research assistant: a Planner decomposes the question, a
Researcher gathers evidence with a search tool, and a Writer drafts a
cited brief — orchestrated as a small state machine in plain Python.**

It runs fully offline with a mock LLM provider and a mock search tool over
a **synthetic** corpus, and the same interfaces plug in OpenAI or Claude
when API keys are available. No API key is needed to run anything here.

## Background

This project is a portfolio demo of the kind of agentic-system work I do
as an AI/ML Engineer — prompt pipelines and tool-using agents built on
OpenAI and Claude APIs. The demo itself uses a deterministic offline mock
provider and a synthetic corpus of 10 invented documents
(`data/corpus.json`), so it runs with no keys and no real data. No result
in this repo is a result from any production system, and the corpus
documents are fictional — they must not be cited as real sources.

## Why this matters in 2026

Agentic systems — planners that decompose work, agents that call tools,
and orchestrators that move shared state through stages — are the core
pattern behind LLM applications in 2026, from research assistants to
coding agents. This project shows the pattern end to end in readable
code: task decomposition, tool calls with auditable counts, a review edge
that retries empty sub-tasks, and a draft where every claim traces to a
retrieved source. It mirrors the LangGraph / CrewAI graph model
(state → nodes → edges) without depending on either framework, so the
same agents could be dropped into a LangGraph graph later with no
rewrite — see [Architecture](#architecture).

## What it does

- **Planner agent** — decomposes any research question into four
  sub-tasks: background, mechanism, trade-offs, practice. Each sub-task
  gets its own search query (focus terms + the question's content words)
  so the four sub-tasks retrieve different evidence.
- **Researcher agent** — calls the search tool once per sub-task
  (auditable tool-call count), then summarises the retrieved snippets.
  A sub-task with no matching documents says so explicitly instead of
  inventing claims.
- **Writer agent** — synthesises the findings into a markdown brief.
  Every section cites its sources by ID, a Sources section lists them
  all, and the draft carries a "verify before reuse" note.
- **Orchestrator** — a small state machine (`plan → research → review →
  write → done`) over a shared `ResearchReport` state. The review edge
  retries any sub-task that came back empty once, with a broader query.
  Every node transition is logged, so a run can be replayed and audited.
- **Provider abstraction** — `MockProvider` (deterministic, offline),
  `OpenAIProvider`, and `ClaudeProvider` share one `complete(prompt) ->
  str` interface. The real providers are optional extras: they are only
  built when you ask for them and fail fast with a clear error if their
  SDK or API key (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`) is missing.
- **Mock search tool** — deterministic keyword search over the synthetic
  corpus, ranked by token overlap. Unrelated queries return nothing
  rather than noise.

## Architecture

![Architecture diagram](docs/architecture.svg)

The orchestrator holds the shared `ResearchReport` state and moves it
through named node functions — the LangGraph pattern (state, nodes,
edges) implemented as plain Python, with no framework dependency.
Mapping it to LangGraph later means turning each node function into a
graph node and the state dataclass into a `TypedDict`; the agents do not
change. (Diagram generated with matplotlib — see
`scripts/make_architecture_diagram.py`.)

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Full research run, offline (mock provider, no API key)
python main.py "How do retrieval-augmented generation systems work?"

# Save the draft and the full JSON report
python main.py "How do multi-agent systems coordinate research?" \
  --output brief.md --json report.json

# Quiet mode: print only the draft
python main.py "How do RAG systems work?" --quiet

# Optional real LLM (needs the key in the environment)
OPENAI_API_KEY=... python main.py "Your question" --provider openai
ANTHROPIC_API_KEY=... python main.py "Your question" --provider claude
```

Or use it as a library:

```python
from research_assistant import run_research

report = run_research("How do retrieval-augmented generation systems work?")
print(report.draft.markdown)
print(f"{len(report.plan)} sub-tasks, {report.source_count} sources, "
      f"{report.tool_calls} tool calls, {report.duration_seconds}s")
```

## Sample output

`python main.py "How do retrieval-augmented generation systems work?"`
(truncated — full draft in `output/brief.md` after a run):

```markdown
# Research brief: How do retrieval-augmented generation systems work?

## task-1

Retrieval-augmented generation pairs a retriever with a generator.
Chunk size trades off context against precision: small chunks retrieve
precisely but lose surrounding context, while large chunks carry context
but dilute the signal. Retrieval evaluation looks at whether the right
passages were fetched and whether the answer stays faithful to them.

- [doc-01] Retrieval-augmented generation: grounding language models
  in external knowledge (https://example.invalid/synth/rag-grounding)
- [doc-02] Chunking and embedding strategies for retrieval systems
  (https://example.invalid/synth/chunking-embedding)
- [doc-03] Evaluating retrieval quality: recall, precision and
  faithfulness (https://example.invalid/synth/evaluating-retrieval)

## Sources

- [doc-01] ... — https://example.invalid/synth/rag-grounding
- [doc-02] ... — https://example.invalid/synth/chunking-embedding
- [doc-03] ... — https://example.invalid/synth/evaluating-retrieval
- [doc-07] ... — https://example.invalid/synth/agent-cost-latency
- [doc-04] ... — https://example.invalid/synth/multi-agent-patterns

_Draft generated from a synthetic demo corpus; verify every claim
against the cited sources before reuse._
```

## Measured results

Measured on this machine with the mock provider (offline, deterministic
runs — re-running a question produces an identical draft; this is covered
by a test). Numbers come from the actual CLI runs, not estimates.

| Question | Sub-tasks | Sources retrieved | Tool calls | Draft words | Run time* |
| --- | --- | --- | --- | --- | --- |
| How do retrieval-augmented generation systems work? | 4 | 4 distinct (3 per sub-task) | 4 | 417 | 0.001 s |
| How do multi-agent systems coordinate research? | 4 | 5 distinct (3 per sub-task) | 4 | 455 | 0.001 s |

\* In-process run time reported by the orchestrator; wall-clock time
including interpreter startup is ~0.08 s. The mock provider makes no
network calls, so these times say nothing about real-LLM latency — with
`--provider openai` or `--provider claude` the same run is dominated by
API latency and token cost, which is exactly the trade-off the corpus
document on agent cost/latency describes.

Test suite: **18 tests, all passing** (`pytest -q` → `18 passed`).
Coverage: planner decomposition and empty-question handling, search
ranking / top-k / empty results, researcher findings and no-source
handling, writer citations, full end-to-end run, determinism, run-log
node order, JSON serialisation, provider errors (unknown name, missing
keys), and CLI output files / quiet mode / invalid provider.

## Tech stack

- **Python 3.12**, typed throughout, dataclasses for all state
- **pytest** for the test suite
- **matplotlib** (diagram generation only)
- No framework dependency for the agent logic — the orchestrator is
  ~120 lines of plain Python; OpenAI / Anthropic SDKs are optional
  extras, installed only if a real provider is used

## Structure

```text
agentic-research-assistant/
├── main.py                        # CLI entry point
├── src/research_assistant/
│   ├── __init__.py                # public API: run_research, models
│   ├── models.py                  # SubTask, Source, Finding, Draft, ResearchReport
│   ├── providers.py               # Mock / OpenAI / Claude LLM providers
│   ├── mock_search.py             # deterministic search over the synthetic corpus
│   ├── agents.py                  # PlannerAgent, ResearcherAgent, WriterAgent
│   └── orchestrator.py            # state machine: plan → research → review → write
├── data/corpus.json               # synthetic corpus (10 invented documents)
├── tests/                         # pytest suite (18 tests)
├── scripts/make_architecture_diagram.py
├── docs/architecture.svg          # architecture diagram
├── requirements.txt
├── pytest.ini
├── LICENSE                        # MIT © Akanksha Ayindla 2026
└── .gitignore
```

## Limitations (honest notes)

- The mock provider summarises by stitching the first sentence of each
  retrieved snippet — it does not generate prose. With a real provider
  the same prompts produce genuinely written summaries and drafts.
- The mock search ranks by keyword overlap, not embeddings; it is a
  stand-in for a vector store, not a replacement.
- The planner's four focuses are fixed by design for reproducibility;
  a production planner would let the LLM choose the decomposition.
- The synthetic corpus covers RAG, agents, and evaluation topics; a
  question far outside it retrieves nothing and the draft says so.
