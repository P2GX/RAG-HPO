from dataclasses import dataclass


@dataclass
class Hit:
    """
    One HPO term found in a clinical note.

    ``start`` and ``end`` locate ``phrase`` in the note as it was passed to
    ``RAGHPO.extract()`` (before any cleaning), as Python string indices with
    ``end`` exclusive, so ``note[hit.start:hit.end]`` is the text that produced
    the hit. They are ``None`` when the phrase the LLM returned could not be found
    in the note (e.g. it was paraphrased); see ``rag_hpo.span``.
    """

    phrase: str
    category: str
    hpo_id: str
    start: int | None = None
    end: int | None = None

    @property
    def has_span(self) -> bool:
        """True if the phrase was located in the note."""
        return self.start is not None and self.end is not None
