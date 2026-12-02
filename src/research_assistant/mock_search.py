"""Mock search tool over a small synthetic corpus.

This stands in for a real web-search / retrieval tool (e.g. Tavily,
Serper, or an internal vector store). Every document is synthetic and
labelled as such in ``data/corpus.json``; nothing here is a real source.
Ranking is a simple token-overlap score so results are deterministic.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from research_assistant.models import Source

_CORPUS_PATH = Path(__file__).resolve().parents[2] / "data" / "corpus.json"

_STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "with",
    "how", "what", "why", "is", "are", "do", "does", "by", "as", "at",
    "it", "its", "from", "into", "than", "then", "that", "this",
}


def _tokens(text: str) -> set[str]:
    """Lowercase word tokens, minus stopwords."""
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if token not in _STOPWORDS
    }


class MockSearchTool:
    """Deterministic keyword search over the bundled synthetic corpus."""

    def __init__(self, corpus_path: Path | None = None) -> None:
        """Load the corpus JSON; ``corpus_path`` overrides the default."""
        path = corpus_path or _CORPUS_PATH
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
        self.documents: list[dict] = raw["documents"]
        self.corpus_note: str = raw.get("note", "")

    def search(self, query: str, top_k: int = 3) -> list[Source]:
        """Return the ``top_k`` documents ranked by token overlap.

        Score is the fraction of query tokens that appear in the
        document's title + text. Documents with a zero score are dropped,
        so an unrelated query returns an empty list instead of noise.
        """
        query_tokens = _tokens(query)
        if not query_tokens:
            return []
        scored: list[tuple[float, dict]] = []
        for doc in self.documents:
            doc_tokens = _tokens(doc["title"] + " " + doc["text"])
            overlap = query_tokens & doc_tokens
            score = round(len(overlap) / len(query_tokens), 3)
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda item: (-item[0], item[1]["id"]))
        return [
            Source(
                id=doc["id"],
                title=doc["title"],
                url=doc["url"],
                snippet=_shorten(doc["text"], 280),
                score=score,
                query=query,
            )
            for score, doc in scored[:top_k]
        ]


def _shorten(text: str, limit: int) -> str:
    """Truncate ``text`` to ``limit`` chars at a word boundary."""
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut + " …"
