"""Index-time document context (contextual retrieval) built from the corpus alone.

Anthropic's contextual retrieval prepends an LLM-written summary of a chunk's
parent document before embedding and BM25 indexing. HotpotQA passages are
already whole Wikipedia intro paragraphs with their title prepended, so there is
no parent document left to summarise. The missing context is how *other*
articles describe this one: for each passage we attach the sentences of other
corpus passages that mention its title exactly (inbound links).

Only passage titles and texts are read. No question, answer, supporting fact or
corpus order enters the context: sources are chosen alphabetically, so the
pooling of paragraphs by question row cannot leak through.
"""

from __future__ import annotations

import html
import re

from .data import Passage

CONTEXT_VERSION = "inbound-mentions-v1"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class TitleMatcher:
    """Find exact corpus-title mentions by checking only matching token n-grams."""

    def __init__(self, passages: list[Passage]) -> None:
        self.patterns: dict[tuple[str, ...], list[tuple[int, str, re.Pattern[str]]]] = {}
        for pos, passage in enumerate(passages):
            title = html.unescape(passage.title)
            tokens = tuple(re.findall(r"\w+", title.casefold()))
            if len(title) >= 3 and tokens:
                pattern = re.compile(r"(?<!\w)" + re.escape(title) + r"(?!\w)", re.I)
                self.patterns.setdefault(tokens, []).append((pos, passage.title, pattern))
        self.max_tokens = max((len(tokens) for tokens in self.patterns), default=0)

    def mentions(self, text: str, anchor_title: str) -> dict[int, re.Pattern[str]]:
        """Corpus positions (ascending) of titles mentioned in `text`, except the anchor."""
        words = [m.group(0) for m in re.finditer(r"\w+", text.casefold())]
        found: dict[int, re.Pattern[str]] = {}
        for start in range(len(words)):
            for width in range(1, min(self.max_tokens, len(words) - start) + 1):
                for pos, title, pattern in self.patterns.get(
                    tuple(words[start : start + width]), ()
                ):
                    if title != anchor_title and pos not in found and pattern.search(text):
                        found[pos] = pattern
        return dict(sorted(found.items()))


def inbound_contexts(
    passages: list[Passage], *, max_sources: int = 3, max_chars: int = 300
) -> list[str]:
    """One context string per passage: up to `max_sources` sentences that mention it."""
    if max_sources < 1 or max_chars < 1:
        raise ValueError("max_sources and max_chars must be positive")
    matcher = TitleMatcher(passages)
    inbound: list[list[tuple[str, str]]] = [[] for _ in passages]
    for source in passages:
        text = html.unescape(source.text)
        sentences = _SENTENCE_END.split(text)
        for pos, pattern in matcher.mentions(text, source.title).items():
            # A title containing "." (e.g. "St. Louis") can straddle the naive
            # split; fall back to the whole paragraph, truncated.
            sentence = next((s for s in sentences if pattern.search(s)), text)
            inbound[pos].append((source.title, sentence[:max_chars]))
    contexts = []
    for items in inbound:
        chosen = sorted(items)[:max_sources]
        joined = " | ".join(f"{title}: {sentence}" for title, sentence in chosen)
        contexts.append(f"Mentioned in: {joined}" if chosen else "")
    return contexts
