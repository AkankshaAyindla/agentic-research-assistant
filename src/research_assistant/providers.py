"""LLM provider abstraction.

The whole project runs offline on :class:`MockProvider`, a deterministic,
rule-based stand-in. :class:`OpenAIProvider` and :class:`ClaudeProvider`
share the same ``complete(prompt) -> str`` interface and are only built
when the caller asks for them; they raise a clear error if their SDK or
API key is missing. No key is ever read from disk by default — only the
environment variables ``OPENAI_API_KEY`` / ``ANTHROPIC_API_KEY``.
"""

from __future__ import annotations

import os
from typing import Protocol


class LLMProvider(Protocol):
    """Minimal interface every provider must implement."""

    name: str

    def complete(self, prompt: str) -> str:
        """Return a completion for ``prompt``."""
        ...


class MockProvider:
    """Deterministic offline stand-in for an LLM.

    It does not generate free text. Instead it answers the three prompt
    shapes the agents use (plan / summarise / draft) with fixed,
    inspectable rules, so runs are reproducible and tests are stable.
    """

    name = "mock"

    def complete(self, prompt: str) -> str:
        """Return a canned response based on the prompt's task marker."""
        if prompt.startswith("PLAN:"):
            return self._plan(prompt)
        if prompt.startswith("SUMMARISE:"):
            return self._summarise(prompt)
        if prompt.startswith("DRAFT:"):
            return self._draft(prompt)
        return "MockProvider: unrecognised prompt shape."

    @staticmethod
    def _plan(prompt: str) -> str:
        """Echo the question back as a planning acknowledgement."""
        question = prompt[len("PLAN:"):].strip()
        return (
            "Plan for: " + question + "\n"
            "Decompose into background, mechanism, trade-offs, "
            "and current practice."
        )

    @staticmethod
    def _summarise(prompt: str) -> str:
        """Condense the supplied source snippets into one paragraph.

        Takes the first sentence of each snippet, so the summary reads
        as prose rather than a mid-sentence cut of concatenated text.
        """
        import re

        body = prompt[len("SUMMARISE:"):].strip()
        lines = [line.strip() for line in body.splitlines() if line.strip()]
        # First line is the sub-task question; the rest are snippets.
        snippets = lines[1:] if len(lines) > 1 else lines
        sentences: list[str] = []
        for snippet in snippets:
            first = re.split(r"(?<=[.!?])\s+", snippet.strip(), maxsplit=1)[0]
            sentences.append(first)
        joined = " ".join(sentences)
        words = joined.split()
        if len(words) > 60:
            return " ".join(words[:60]) + " …"
        return joined

    @staticmethod
    def _draft(prompt: str) -> str:
        """Return the findings block unchanged; the Writer formats it."""
        return prompt[len("DRAFT:"):].strip()


class OpenAIProvider:
    """Thin wrapper around the OpenAI chat API (optional, key required)."""

    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        """Build the client; fail fast when the key or SDK is missing."""
        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set; set it or use the mock provider."
            )
        try:
            from openai import OpenAI  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "openai package is not installed; run "
                "`pip install openai` or use the mock provider."
            ) from exc
        self._client = OpenAI(api_key=api_key)
        self._model = model

    def complete(self, prompt: str) -> str:
        """Send ``prompt`` to the model and return the text reply."""
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.choices[0].message.content or ""


class ClaudeProvider:
    """Thin wrapper around the Anthropic Messages API (optional)."""

    name = "claude"

    def __init__(self, model: str = "claude-sonnet-4-20250514") -> None:
        """Build the client; fail fast when the key or SDK is missing."""
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set; set it or use the mock provider."
            )
        try:
            from anthropic import Anthropic  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dep
            raise RuntimeError(
                "anthropic package is not installed; run "
                "`pip install anthropic` or use the mock provider."
            ) from exc
        self._client = Anthropic(api_key=api_key)
        self._model = model

    def complete(self, prompt: str) -> str:
        """Send ``prompt`` to the model and return the text reply."""
        response = self._client.messages.create(
            model=self._model,
            max_tokens=1024,
            messages=[{"role": "user", "content": prompt}],
        )
        blocks = [b for b in response.content if b.type == "text"]
        return "\n".join(b.text for b in blocks)


def get_provider(name: str) -> LLMProvider:
    """Return a provider by name: ``mock`` (default), ``openai``, ``claude``."""
    providers = {
        "mock": MockProvider,
        "openai": OpenAIProvider,
        "claude": ClaudeProvider,
    }
    try:
        return providers[name.lower()]()
    except KeyError as exc:
        raise ValueError(
            f"Unknown provider {name!r}; choose one of: "
            + ", ".join(sorted(providers))
        ) from exc
