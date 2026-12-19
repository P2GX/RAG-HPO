"""Locate LLM-extracted phrases in the clinical note they came from.

The extraction LLM returns phrases only, never character offsets, so spans are
recovered afterwards by searching the note. The prompts ask for phrases "exactly
as written", which makes this reliable in most cases, but the LLM may still change
case, punctuation or spacing, and the note it saw may have been cleaned
(``PipelineConfig.clean_notes``: ASCII only, whitespace collapsed). Matching
therefore runs in tiers, from strict to loose:

1. exact substring;
2. case-insensitive substring;
3. normalized substring: letters and digits only (accents stripped, lower case),
   so ``"tonic clonic"`` finds ``"Tonic-clonic"`` and cleaning does not matter;
4. fuzzy (``rapidfuzz.fuzz.partial_ratio_alignment``) above ``fuzzy_cutoff``,
   snapped to word boundaries.

If nothing matches (the LLM paraphrased, e.g. "delayed development" for
"development was delayed") the span is ``None``: a wrong offset would be worse
than none.

Offsets are Python string indices into the note, end exclusive:
``note[start:end]`` is the matched text.
"""

from __future__ import annotations

import unicodedata
from typing import Iterable, Sequence

from rapidfuzz import fuzz

Span = tuple[int, int]

DEFAULT_FUZZY_CUTOFF = 85.0


def _normalize(text: str) -> tuple[str, list[int]]:
    """Lower-case ASCII letters/digits of ``text`` and, for each, its index in ``text``."""
    chars: list[str] = []
    index: list[int] = []
    for i, c in enumerate(text):
        for d in unicodedata.normalize("NFKD", c):
            if d.isascii() and d.isalnum():
                chars.append(d.lower())
                index.append(i)
    return "".join(chars), index


def _occurrences(haystack: str, needle: str) -> Iterable[int]:
    """Start positions of ``needle`` in ``haystack``, overlapping ones included."""
    if not needle:
        return
    i = haystack.find(needle)
    while i != -1:
        yield i
        i = haystack.find(needle, i + 1)


def _word_bounded(text: str, start: int, end: int) -> bool:
    before = start == 0 or not text[start - 1].isalnum()
    after = end == len(text) or not text[end].isalnum()
    return before and after


def _overlaps(span: Span, taken: Iterable[Span]) -> bool:
    return any(span[0] < e and s < span[1] for s, e in taken)


def _snap_to_words(text: str, start: int, end: int) -> Span | None:
    """Grow a span to whole words, then trim non-alphanumeric characters at its edges."""
    while start > 0 and text[start - 1].isalnum():
        start -= 1
    while end < len(text) and text[end].isalnum():
        end += 1
    while start < end and not text[start].isalnum():
        start += 1
    while end > start and not text[end - 1].isalnum():
        end -= 1
    return (start, end) if start < end else None


def _candidates(
    text: str, phrase: str, norm_text: str, norm_index: list[int]
) -> list[tuple[int, Span]]:
    """(tier, span) for every exact, case-insensitive and normalized occurrence."""
    found: dict[Span, int] = {}
    for tier, (hay, needle) in enumerate(
        ((text, phrase), (text.lower(), phrase.lower()))
    ):
        # str.lower() can change length for a few non-ASCII characters; the
        # case-insensitive tier is only valid where it does not.
        if len(hay) != len(text):
            continue
        for s in _occurrences(hay, needle):
            found.setdefault((s, s + len(needle)), tier)

    norm_phrase, _ = _normalize(phrase)
    for s in _occurrences(norm_text, norm_phrase):
        span = (norm_index[s], norm_index[s + len(norm_phrase) - 1] + 1)
        found.setdefault(span, 2)
    return [(tier, span) for span, tier in found.items()]


def find_span(
    text: str,
    phrase: str,
    taken: Sequence[Span] = (),
    fuzzy_cutoff: float | None = DEFAULT_FUZZY_CUTOFF,
    *,
    _norm: tuple[str, list[int]] | None = None,
) -> Span | None:
    """
    Best span of ``phrase`` in ``text``, or ``None``.

    Occurrences that do not overlap ``taken`` are preferred (so a phrase the LLM
    reported twice gets two different spans), then stricter tiers, then matches
    on word boundaries, then the earliest. ``fuzzy_cutoff=None`` disables fuzzy
    matching.
    """
    phrase = phrase.strip()
    if not text or not phrase:
        return None
    norm_text, norm_index = _norm or _normalize(text)

    cands = _candidates(text, phrase, norm_text, norm_index)
    if cands:
        _, best = min(
            cands,
            key=lambda c: (
                _overlaps(c[1], taken),
                c[0],
                not _word_bounded(text, *c[1]),
                c[1][0],
            ),
        )
        return best

    if fuzzy_cutoff is None:
        return None
    align = fuzz.partial_ratio_alignment(
        phrase.lower(), text.lower(), score_cutoff=fuzzy_cutoff
    )
    if align is None:
        return None
    return _snap_to_words(text, align.dest_start, align.dest_end)


def locate_spans(
    text: str, phrases: Sequence[str], fuzzy_cutoff: float | None = DEFAULT_FUZZY_CUTOFF
) -> list[Span | None]:
    """
    Spans of all ``phrases`` (as returned for one note) in ``text``, in input order.

    Longer phrases are placed first, so that a short phrase ("seizures") prefers an
    occurrence outside a longer one ("recurrent tonic-clonic seizures") when the
    note has one, and repeated phrases take successive occurrences.
    """
    norm = _normalize(text or "")
    out: list[Span | None] = [None] * len(phrases)
    taken: list[Span] = []
    order = sorted(range(len(phrases)), key=lambda i: -len(str(phrases[i] or "")))
    for i in order:
        phrase = phrases[i]
        if not isinstance(phrase, str):
            continue
        span = find_span(text, phrase, taken, fuzzy_cutoff, _norm=norm)
        out[i] = span
        if span is not None:
            taken.append(span)
    return out
