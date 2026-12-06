"""Pipeline settings, with presets for the current notebook and for the published paper.

``PipelineConfig.current()`` is the default and keeps the behaviour of this package
as before (a port of the July 2025 rewrite of the PoseyPod notebook).

``PipelineConfig.paper()`` reproduces the pipeline that was benchmarked in
Garcia et al., Genome Medicine 2025 (doi:10.1186/s13073-025-01521-w), as it stood
in the PoseyPod/RAG-HPO repository between Dec 2024 and Apr 2025 (commits
6b00779, d4c03df, 09706e6, 25c1ea7):

- prompts: the 2024 extraction prompt (``{"findings": [...]}``) and the free-text
  mapping prompt;
- embeddings: fastembed ``BAAI/bge-small-en-v1.5``, queries embedded without the
  BGE query prefix;
- vector database: the phrase dictionary published with the paper (Additional
  file 1, downloaded and cached on first use; see ``rag_hpo.paper_dictionary``),
  one row per phrase (build it with ``variant="paper"``);
- retrieval: 800 nearest rows, the first 20 distinct (phrase, HPO ID) pairs;
- local matching: exact match of the cleaned phrase against those 20 candidates only;
- mapping: candidates listed as ``- phrase (HP:id)``, every HP ID in the reply kept;
- notes are sent to the LLM uncleaned.

Use it with an LLM client that does not force JSON output (``json_mode=False``) and
a low temperature; the paper notebook's default was 0.2.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

from rag_hpo.constants import PAPER_PROMPTS, PROMPTS

Variant = Literal["current", "paper"]


@dataclass(frozen=True)
class PipelineConfig:
    variant: Variant = "current"
    # Prompts
    system_message_extract: str = PROMPTS["system_message_I"]
    system_message_map: str = PROMPTS["system_message_II"]
    # Note cleaning before the LLM sees the note (latin1/utf-8 round trip, ASCII only)
    clean_notes: bool = True
    # Embed queries with the model's query encoder (adds the BGE query prefix for fastembed)
    use_query_encoder: bool = True
    # Retrieval
    search_k: int = 500
    n_candidates: int = 15
    # "hp_id": at most one candidate per HPO term; "phrase": one per (phrase, HPO ID) pair
    dedupe_candidates_by: Literal["hp_id", "phrase"] = "hp_id"
    # "fuzzy": bag-of-words / set / substring / fuzzy>=80 rules (current);
    # "exact": cleaned phrase must equal a candidate phrase (paper)
    local_match: Literal["fuzzy", "exact"] = "fuzzy"
    # "json": JSON payload, one ID or null (current);
    # "paper": "Query/Original Sentence/Context" text, all HP IDs in the reply kept
    mapping_style: Literal["json", "paper"] = "json"
    # Paper mapping only: drop returned IDs that were not among the candidates
    restrict_to_candidates: bool = False

    @classmethod
    def current(cls) -> PipelineConfig:
        """This package's default: the July 2025 notebook rewrite."""
        return cls()

    @classmethod
    def paper(cls) -> PipelineConfig:
        """The pipeline benchmarked in Garcia et al., Genome Medicine 2025."""
        return cls(
            variant="paper",
            system_message_extract=PAPER_PROMPTS["system_message_I"],
            system_message_map=PAPER_PROMPTS["system_message_II"],
            clean_notes=False,
            use_query_encoder=False,
            search_k=800,
            n_candidates=20,
            dedupe_candidates_by="phrase",
            local_match="exact",
            mapping_style="paper",
            restrict_to_candidates=False,
        )

    def with_(self, **changes) -> PipelineConfig:
        """Copy with some fields changed, e.g. ``PipelineConfig.paper().with_(n_candidates=30)``."""
        return replace(self, **changes)
