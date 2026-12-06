import re

import pandas as pd

from rag_hpo.constants import PHENO_ID
from rag_hpo.ontology import Ontology

_COLUMNS = [
    "hp_id",
    "phrase",
    "organ_system",
    "lineage",
    "definition",
    "alt_ids",
    "snomedct",
    "umls",
]


class HPODataframeBuilder:
    def __init__(self, ontology: Ontology):
        self._ontology = ontology
        self._pattern = re.compile(r"(.+?):(.+)")
        self._clean_abnormality = re.compile(r"(?i)^Abnormality of(?: the)?\s*")
        self._meta_cache: dict[str, dict[str, str]] = {}

    def build_hpo_dataframe(self, limit: int | None = None) -> pd.DataFrame:
        """Builds the HPO dataframe."""

        records = []
        terms = (
            list(self._ontology.terms())[:limit]
            if limit
            else list(self._ontology.terms())
        )

        terms = [t for t in terms if not t.obsolete]

        for term in terms:
            hp_id = term.id
            label = term.name
            definition = term.definition or ""
            synonyms = [syn.description for syn in term.synonyms]

            # ── ALT IDs ──
            alt_ids = self._sort_by_numeric(list(term.alternate_ids))

            # ── XREFS ──
            snomedct, umls = self._xrefs(term)

            # ── LINEAGE ──
            paths = self._ontology.root_to_node_paths(hp_id) or [
                [self._ontology.root_id(), hp_id]
            ]
            for path_ids in paths:
                lineage_str = " -> ".join(
                    f"{self._ontology.get_label(i)} ({i})" for i in path_ids
                )

                # ── ORGAN SYSTEM ──
                if PHENO_ID in path_ids:
                    idx = path_ids.index(PHENO_ID)
                    organ = (
                        self._ontology.get_label(path_ids[idx + 1]) or "Other"
                        if idx + 1 < len(path_ids)
                        else "Other"
                    )
                else:
                    organ = "Other"
                organ_system = self._clean_abnormality.sub("", organ).title()

                # ── EMIT ROWS ──
                for phrase in [label] + synonyms:
                    if not phrase:
                        continue
                    # **Only title-case** the phrase; do NOT strip anything from it
                    clean_phrase = phrase.title()

                    records.append(
                        {
                            "hp_id": hp_id,
                            "phrase": clean_phrase,
                            "organ_system": organ_system,
                            "lineage": lineage_str,
                            "definition": definition,
                            "alt_ids": ";".join(alt_ids),
                            "snomedct": ";".join(snomedct),
                            "umls": ";".join(umls),
                        }
                    )

        return pd.DataFrame(
            records,
            columns=[
                "hp_id",
                "phrase",
                "organ_system",
                "lineage",
                "definition",
                "alt_ids",
                "snomedct",
                "umls",
            ],
        )

    def build_paper_dataframe(self, addons: pd.DataFrame | None = None) -> pd.DataFrame:
        """Phrase table rebuilt from the ontology the way the paper's was built.

        Fallback for when the published dictionary (``rag_hpo.paper_dictionary``)
        is not available. For every term the label, the synonyms, the definition
        and any ``HPO_addons.csv`` phrases are lower-cased (``_`` to space) and kept
        once each, so every (hp_id, phrase) pair appears exactly once, whatever the
        number of paths to the root. Parentheses are kept, as in the published
        dictionary. Obsolete terms are skipped.

        ``addons`` needs the columns ``HP_ID`` and ``info``.
        """
        extra: dict[str, list[str]] = {}
        if addons is not None:
            for hp_id, info in zip(addons["HP_ID"], addons["info"]):
                if isinstance(info, str) and info:
                    extra.setdefault(str(hp_id).strip(), []).append(info)

        records = []
        for term in self._ontology.terms():
            if term.obsolete or not term.id.startswith("HP:"):
                continue
            texts = [term.name or ""]
            texts += [syn.description for syn in term.synonyms]
            texts += [str(term.definition or "")] + extra.get(term.id, [])

            meta = self._term_metadata(term.id)
            seen: set[str] = set()
            for text in texts:
                phrase = self.paper_clean(text) if text else ""
                if not phrase.strip() or phrase in seen:
                    continue
                seen.add(phrase)
                records.append({"hp_id": term.id, "phrase": phrase, **meta})

        return pd.DataFrame(records, columns=_COLUMNS)

    def build_dataframe_from_phrases(self, phrases: pd.DataFrame) -> pd.DataFrame:
        """Phrase table from a given list of (hp_id, phrase) pairs, e.g. the
        dictionary published with the paper. Phrases are used as they are; term
        metadata comes from the ontology (left empty for IDs it does not know)."""
        records = [
            {"hp_id": hp_id, "phrase": phrase, **self._term_metadata(hp_id)}
            for hp_id, phrase in zip(phrases["hp_id"], phrases["phrase"])
        ]
        return pd.DataFrame(records, columns=_COLUMNS)

    @staticmethod
    def paper_clean(text: str) -> str:
        """Phrase cleaning of the published dictionary: lower case, ``_`` to space."""
        return text.replace("_", " ").lower()

    def _term_metadata(self, hp_id: str) -> dict[str, str]:
        if hp_id in self._meta_cache:
            return self._meta_cache[hp_id]
        try:
            term = self._ontology.get_term(hp_id)
        except KeyError:
            term = None
        if term is None:
            meta = {c: "" for c in _COLUMNS[2:]}
            meta["organ_system"] = "Other"
        else:
            snomedct, umls = self._xrefs(term)
            paths = self._ontology.root_to_node_paths(hp_id) or [
                [self._ontology.root_id(), hp_id]
            ]
            shortest = min(paths, key=len)
            if PHENO_ID in shortest and shortest.index(PHENO_ID) + 1 < len(shortest):
                organ = self._ontology.get_label(shortest[shortest.index(PHENO_ID) + 1])
            else:
                organ = "Other"
            meta = {
                "organ_system": self._clean_abnormality.sub(
                    "", organ or "Other"
                ).title(),
                "lineage": " -> ".join(
                    f"{self._ontology.get_label(i)} ({i})" for i in shortest
                ),
                "definition": str(term.definition or ""),
                "alt_ids": ";".join(self._sort_by_numeric(list(term.alternate_ids))),
                "snomedct": ";".join(snomedct),
                "umls": ";".join(umls),
            }
        self._meta_cache[hp_id] = meta
        return meta

    def _xrefs(self, term) -> tuple[list[str], list[str]]:
        snomedct, umls = [], []
        for xr in term.xrefs:
            txt = str(xr)
            m = self._pattern.search(txt)
            ent = m.group(1) if m else txt
            pre, _, _ = ent.partition(":")
            if pre.upper() == "UMLS":
                umls.append(ent)
            elif pre.upper().startswith("SNOMED"):
                snomedct.append(ent)
        return self._sort_by_numeric(snomedct), self._sort_by_numeric(umls)

    @staticmethod
    def _sort_by_numeric(entries: list[str]) -> list[str]:
        def key_fn(e: str):
            digs = "".join(filter(str.isdigit, e))
            return int(digs) if digs else float("inf")

        return sorted(entries, key=key_fn)
