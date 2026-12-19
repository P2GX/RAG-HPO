import json
import logging
import os
import re
import string
import time
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Self

import faiss
import numpy as np
import pandas as pd
import pronto
from numpy.typing import NDArray
from rapidfuzz import fuzz
from tabulate import tabulate

from rag_hpo._macos import limit_openmp
from rag_hpo.checkpoint_store import CheckpointStore
from rag_hpo.config import PipelineConfig
from rag_hpo.embedder import Embedder
from rag_hpo.embedding_model import EmbeddingModel
from rag_hpo.hit import Hit
from rag_hpo.hpo_doc import HPODoc
from rag_hpo.llm_client import ILLMClient
from rag_hpo.span import locate_spans
from rag_hpo.utils import (
    _JSON_OBJECT_PATTERN,
    _NON_ASCII_PATTERN,
    _WHITESPACE_PATTERN,
    _WORD_PATTERN,
    _clean_text,
)

logger = logging.getLogger(__name__)

# Pipeline stages that get checkpointed (in order). "input" marks a resumable run.
_CHECKPOINT_KEYS = ("input", "processed", "combined", "exact", "non_exact", "final")
# Columns every per-note findings frame must have.
_FINDING_COLS = [
    "phrase",
    "category",
    "unique_metadata",
    "original_sentence",
    "patient_id",
    "start",
    "end",
]
_HP_ID_PATTERN = re.compile(r"HP:\d+")
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)
_PAPER_CONTEXT_HEADER = (
    "Context: The following related information is available to assist in "
    "determining the appropriate HPO terms:"
)


def _span_or_none(start, end) -> tuple[int | None, int | None]:
    """Offsets as ints, or (None, None) when missing (NaN after a DataFrame round trip)."""
    if start is None or end is None or pd.isna(start) or pd.isna(end):
        return None, None
    return int(start), int(end)


def _paper_match_clean(text: str) -> str:
    """Text cleaning of the paper-era exact-match step: lower case, no punctuation."""
    return text.lower().translate(_PUNCT_TABLE).strip()


class RAGHPO:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        llm_client: ILLMClient,
        meta_path: Path | str = "hpo_meta.json",
        vec_path: Path | str = "hpo_embedded.npz",
        config: PipelineConfig | None = None,
    ):
        """
        config:
            Pipeline settings. Defaults to ``PipelineConfig.current()``; use
            ``PipelineConfig.paper()`` (with a vector database built with
            ``variant="paper"``) to reproduce the published benchmark.
        """
        limit_openmp()
        self._config = config or PipelineConfig.current()
        self._embedding_model = embedding_model
        self._llm_client = llm_client
        self._meta_path = Path(meta_path)
        self._vec_path = Path(vec_path)

        # Loaded lazily on first extract() call.
        self._docs: list[dict[str, Any]] | None = None
        self._index: faiss.Index | None = None
        self._cluster_index: defaultdict | None = None

    @classmethod
    def inti_and_create_embeddings(
        cls,
        ontology: pronto.Ontology,
        embedding_model: EmbeddingModel,
        llm_client: ILLMClient,
        hp_meta_file: Path,
        emb_file: Path,
        config: PipelineConfig | None = None,
        dictionary: Path | str | None = "published",
        addons_csv: Path | str | None = "bundled",
    ) -> Self:
        """
        Build the HPO vector database from an ontology and return a ready-to-use instance.

        Builds a dataframe of HPO terms from the ontology, embeds them with
        ``embedding_model``, and writes the term metadata and embedding matrix to
        disk. The returned instance reads those files lazily on its first
        ``extract()`` call. Use this the first time, or whenever the ontology or
        embedding model changes; otherwise construct ``RAGHPO`` directly with the
        existing files.

        Args:
            ontology: The HPO ontology to build the term dataframe from.
            embedding_model: Model used to embed the HPO terms. The same model
                must be used at query time, so it is also passed to the new instance.
            llm_client: Client for the LLM used in phenotype extraction and mapping.
            hp_meta_file: Path to write the term metadata (JSON) to.
            emb_file: Path to write the embedding matrix (.npz) to.

        Returns:
            A ``RAGHPO`` instance configured to use the newly written files.

            config: Pipeline settings; ``config.variant`` decides how the vector
                database is built. Defaults to ``PipelineConfig.current()``.
            dictionary: ``variant="paper"`` only. Phrase source: the dictionary
                published with the paper (``"published"``, downloaded and cached on
                first use), a local copy of it (a path), or ``None`` to rebuild the
                phrases from the ontology (see ``Embedder.build_vector_db``).
            addons_csv: Extra phrases for ``variant="paper"`` with
                ``dictionary=None``.

        Note:
            Existing files at ``hp_meta_file`` and ``emb_file`` are overwritten.
        """
        config = config or PipelineConfig.current()
        embedder = Embedder(embedding_model)
        embedder.build_vector_db(
            ontology,
            hp_meta_file,
            emb_file,
            variant=config.variant,
            addons_csv=addons_csv,
            dictionary=dictionary,
        )
        return cls(embedding_model, llm_client, hp_meta_file, emb_file, config=config)

    def extract(
        self,
        notes: pd.DataFrame | Iterable[str],
        system_message_extract: str | None = None,
        system_message_map: str | None = None,
        checkpoint_dir: Path | str | None = None,
        notes_checkpoint_every: int = 20,
        mapping_checkpoint_every: int = 50,
    ) -> dict[str, list[Hit]]:
        """
        Run the full HPO extraction pipeline on new notes.

        notes:
            DataFrame with a 'clinical_note' column (optionally 'patient_id'),
            or a list of note strings.
        system_message_extract:
            System prompt for phenotype extraction from notes (notebook: system_message_I).
            Defaults to the prompt of the pipeline config.
        system_message_map:
            System prompt for mapping phrases to HPO candidates (notebook: system_message_II).
            Defaults to the prompt of the pipeline config.
        checkpoint_dir:
            If given, progress is checkpointed there so a failed run can be
            continued with extract_from_checkpoint(). Must not already hold
            checkpoints from another run. Checkpoints are deleted on success.

        Returns a DataFrame with columns ['patient_id', 'HPO_Terms'], where
        HPO_Terms is a list of {'phrase', 'category', 'HPO_Term'} dicts.
        """
        if notes is None:
            raise ValueError(
                "notes is required; use extract_from_checkpoint() to resume."
            )

        store = CheckpointStore(checkpoint_dir, _CHECKPOINT_KEYS)
        existing = store.existing()
        if existing:
            raise FileExistsError(
                f"{checkpoint_dir} already holds checkpoints ({', '.join(existing)}). "
                "Use extract_from_checkpoint() to resume that run, or delete them first."
            )

        if not isinstance(notes, pd.DataFrame):
            notes = pd.DataFrame({"clinical_note": list(notes)})
        state = store.empty_state()
        state["input"] = self._validate_input(notes, clean=self._config.clean_notes)
        store.save(state, ["input"])

        res_df = self._run_pipeline(
            state,
            store,
            system_message_extract or self._config.system_message_extract,
            system_message_map or self._config.system_message_map,
            notes_checkpoint_every,
            mapping_checkpoint_every,
        )
        return self._to_hits(res_df)

    def extract_from_checkpoint(
        self,
        checkpoint_dir: Path | str,
        system_message_extract: str | None = None,
        system_message_map: str | None = None,
        notes_checkpoint_every: int = 20,
        mapping_checkpoint_every: int = 50,
    ) -> dict[str, list[Hit]]:
        """
        Resume a run that extract() started with the same checkpoint_dir.

        Finished stages are skipped and the notes stage continues from the last
        saved note. Use the same system messages as the original run, otherwise
        results mix outputs from different prompts.

        Returns the same frame as extract().
        """
        store = CheckpointStore(checkpoint_dir, _CHECKPOINT_KEYS)
        if not store.exists():
            raise FileNotFoundError(
                f"No checkpoint to resume from in {checkpoint_dir}."
            )

        state = store.load()
        logger.info("Resuming from checkpoint in %s", checkpoint_dir)

        res_df = self._run_pipeline(
            state,
            store,
            system_message_extract or self._config.system_message_extract,
            system_message_map or self._config.system_message_map,
            notes_checkpoint_every,
            mapping_checkpoint_every,
        )
        return self._to_hits(res_df)

    @staticmethod
    def _to_hits(res_df: pd.DataFrame) -> dict[str, list[Hit]]:
        """One Hit per HPO ID; a phrase mapped to "HP:1, HP:2" (paper mapping) gives two."""
        out = defaultdict(list)
        for row in res_df.to_dict(orient="records"):
            for hit in row["HPO_Terms"]:
                hpo = hit["HPO_Term"]
                ids = (
                    [h.strip() for h in hpo.split(",")]
                    if isinstance(hpo, str)
                    else [hpo]
                )
                start, end = _span_or_none(hit.get("start"), hit.get("end"))
                for hpo_id in ids:
                    if hpo_id:
                        out[row["patient_id"]].append(
                            Hit(
                                phrase=hit["phrase"],
                                category=hit["category"],
                                hpo_id=hpo_id,
                                start=start,
                                end=end,
                            )
                        )
        return out

    @staticmethod
    def has_checkpoint(checkpoint_dir: Path | str) -> bool:
        """True if checkpoint_dir holds a run that extract_from_checkpoint() can resume."""
        return CheckpointStore(checkpoint_dir, _CHECKPOINT_KEYS).exists()

    def _run_pipeline(
        self,
        state: dict[str, pd.DataFrame | None],
        store: CheckpointStore,
        system_message_extract: str,
        system_message_map: str,
        notes_checkpoint_every: int,
        mapping_checkpoint_every: int,
    ) -> pd.DataFrame:
        start = time.time()
        self._ensure_index()

        try:
            self._stage_process_notes(
                state, store, system_message_extract, notes_checkpoint_every
            )
            self._stage_split(state, store)
            self._stage_map_non_exact(
                state, store, system_message_map, mapping_checkpoint_every
            )
            self._stage_compile(state, store)
        except Exception:
            logger.exception("Pipeline error. Saving progress for resume.")
            store.save(state)
            raise

        store.clear()
        logger.info("Pipeline completed in %.2fs", time.time() - start)
        return state["final"]

    def _ensure_index(self):
        if self._index is not None:
            return
        docs, emb_matrix, variant = self._load_vector_db(
            self._meta_path, self._vec_path
        )
        if variant is not None and variant != self._config.variant:
            logger.warning(
                "Vector database %s was built with variant %r but the pipeline config "
                "is %r; rebuild it with the matching variant to reproduce that setup.",
                self._meta_path,
                variant,
                self._config.variant,
            )
        self._index = self._create_faiss_index(emb_matrix, metric="cosine")
        self._docs = docs
        self._cluster_index = self._build_cluster_index(docs)

    def _stage_process_notes(
        self, state, store: CheckpointStore, system_message, every
    ):
        inp = state["input"]
        done = (
            set(state["processed"]["row"]) if state["processed"] is not None else set()
        )
        todo = [i for i in range(len(inp)) if i not in done]
        if not todo:
            logger.info("All notes already processed.")
            if state["combined"] is None:
                state["combined"] = pd.DataFrame(columns=_FINDING_COLS)
            return

        parts = [state["combined"]] if state["combined"] is not None else []
        for n, i in enumerate(todo):
            row = inp.iloc[i]
            # Spans refer to the note as the user passed it; checkpoints written
            # before spans existed have no "source_note" column.
            res = self._process_row(
                row["clinical_note"],
                system_message,
                source_note=row.get("source_note", row["clinical_note"]),
            )
            if not res.empty:
                res["patient_id"] = row["patient_id"]
                parts.append(res)
            done.add(i)

            if n % every == 0 or n == len(todo):
                state["combined"] = (
                    pd.concat(parts, ignore_index=True)
                    if parts
                    else pd.DataFrame(columns=_FINDING_COLS)
                )
                state["processed"] = pd.DataFrame({"row": sorted(done)})
                store.save(state, ["combined", "processed"])

    def _stage_split(self, state, store: CheckpointStore):
        if state["exact"] is not None and state["non_exact"] is not None:
            logger.info("Skipped splitting; checkpoint exists.")
            return

        df = state["combined"].copy()
        if "HPO_Term" not in df.columns:
            df["HPO_Term"] = None
        df["HPO_Term"] = df["HPO_Term"].astype(object)

        if not df.empty:
            if self._config.local_match == "exact":
                match = lambda phrase, metadata: self._exact_match_paper(  # noqa: E731
                    phrase, metadata
                )
            else:
                match = lambda phrase, metadata: self._extract_hpo_term(  # noqa: E731
                    phrase, metadata, self._cluster_index
                )
            df["HPO_Term"] = [
                hp if isinstance(hp, str) else match(phrase, metadata)
                for phrase, metadata, hp in zip(
                    df["phrase"], df["unique_metadata"], df["HPO_Term"]
                )
            ]

        state["exact"], state["non_exact"] = self._split_exact_nonexact(df, "HPO_Term")
        store.save(state, ["exact", "non_exact"])

    def _stage_map_non_exact(
        self, state, store: CheckpointStore, system_message, every
    ):
        non_ex = state["non_exact"].copy()
        for col in ("HPO_Term", "llm_parse_reason", "raw_llm_resp"):
            if col not in non_ex.columns:
                non_ex[col] = None
            non_ex[col] = non_ex[col].astype(object)

        todo = non_ex.index[
            (non_ex["category"] == "Abnormal") & non_ex["HPO_Term"].isna()
        ]
        if todo.empty:
            logger.info("No non-exact entries to process.")
            return

        logger.info("Generating HPO for %d entries...", len(todo))
        for n, idx in enumerate(todo):
            if self._config.mapping_style == "paper":
                rec = self._generate_hpo_terms_paper(
                    non_ex.loc[[idx]], system_message
                ).iloc[0]
            else:
                rec = self._generate_hpo_terms(non_ex.loc[[idx]], system_message).iloc[
                    0
                ]
            hp = rec["HPO_Terms"][0]["HPO_Term"]
            non_ex.loc[idx, "llm_parse_reason"] = rec["llm_parse_reason"]
            non_ex.loc[idx, "raw_llm_resp"] = rec["raw_llm_resp"]
            non_ex.loc[idx, "HPO_Term"] = hp or "No Candidate Fit"

            if n % every == 0 or n == len(todo):
                state["non_exact"] = non_ex.copy()
                store.save(state, ["non_exact"])

    def _stage_compile(self, state, store: CheckpointStore):
        if state["final"] is not None:
            logger.info("Skipped final compilation; checkpoint exists.")
            return

        merged = pd.concat([state["exact"], state["non_exact"]], ignore_index=True)
        merged = merged.dropna(subset=["HPO_Term"])
        for col in ("start", "end"):  # checkpoints from before spans existed
            if col not in merged.columns:
                merged[col] = None
        if merged.empty:
            final = pd.DataFrame(columns=["patient_id", "HPO_Terms"])
        else:
            final = (
                merged.groupby("patient_id")[
                    ["phrase", "category", "HPO_Term", "start", "end"]
                ]
                .apply(lambda g: g.to_dict("records"))
                .reset_index(name="HPO_Terms")
            )
        state["final"] = final
        store.save(state, ["final"])

    @staticmethod
    def _prompt_for_notes() -> pd.DataFrame:
        if input("Manual notes? (yes/no): ").strip().lower() == "yes":
            notes = []
            while True:
                note = input("Note (or 'done'): ")
                if note.strip().lower() == "done":
                    break
                notes.append(note)
            return pd.DataFrame({"clinical_note": notes})
        while True:
            fname = input("CSV filename: ").strip()
            try:
                return pd.read_csv(fname)
            except Exception as e:
                logger.error("Error loading CSV %r: %s", fname, e)

    @staticmethod
    def _process_results(final_df: pd.DataFrame):
        # Handles output of final results (CSV or display)
        if final_df.empty:
            logger.info("No final results to process.")
            return
        choice = (
            input("Save results as CSV or display? (save/display): ").strip().lower()
        )
        if choice == "save":
            fname = input("Output CSV filename (e.g., results.csv): ").strip()
            if not fname:
                logger.warning("Filename cannot be empty. Skipping save.")
                return
            rows = []
            for idx, r in final_df.iterrows():
                pid = r.get("patient_id", idx)
                for term in r.get("HPO_Terms", []):
                    ph = term.get("phrase", "").strip()
                    cat = term.get("category", "")
                    hp = term.get("HPO_Term") or ""
                    if isinstance(hp, str):
                        hp = hp.replace("HP:HP:", "HP:")
                    if hp:
                        rows.append(
                            {
                                "Patient ID": pid,
                                "Category": cat,
                                "Phenotype name": ph,
                                "HPO ID": hp,
                            }
                        )
                    else:
                        logger.warning(
                            "Blank HPO_Term for patient %s, phrase %r, category %r "
                            "- not included in CSV.",
                            pid,
                            ph,
                            cat,
                        )
            if rows:
                pd.DataFrame(rows).to_csv(fname, index=False)
                logger.info("Saved tabular results to %s", fname)
            else:
                logger.info("No valid HPO terms to save in tabular format.")
            raw_name = f"{os.path.splitext(fname)[0]}_json_raw.csv"
            final_df.to_csv(raw_name, index=False)
            logger.info("Saved raw JSON results to %s", raw_name)
        elif choice == "display":
            tbl = []
            for idx, r in final_df.iterrows():
                pid = r.get("patient_id", idx)
                for term in r.get("HPO_Terms", []):
                    hp = term.get("HPO_Term") or ""
                    if isinstance(hp, str):
                        hp = hp.replace("HP:HP:", "HP:")
                    tbl.append(
                        {
                            "Case": f"Case {pid}",
                            "Category": term.get("category", ""),
                            "Phenotype name": term.get("phrase", "").strip(),
                            "HPO ID": hp,
                        }
                    )
            if tbl:
                logger.info(
                    "Results:\n%s",
                    tabulate(pd.DataFrame(tbl), headers="keys", tablefmt="psql"),
                )
            else:
                logger.info("No terms to display.")
        else:
            logger.warning(
                "Invalid choice %r; please enter 'save' or 'display'.", choice
            )

    def _embed_query(self, text: str, metric: str = "cosine"):
        encode = (
            self._embedding_model.encode_queries
            if self._config.use_query_encoder
            else self._embedding_model.encode
        )
        vec = np.ascontiguousarray(np.asarray(encode([text]), dtype=np.float32))
        if vec.ndim == 1:
            vec = vec.reshape(1, -1)
        if metric == "cosine":
            faiss.normalize_L2(vec)
        return vec

    @staticmethod
    def _clean_note(text: str) -> str:
        text = text.encode("latin1", errors="ignore").decode("utf-8", errors="ignore")
        text = unicodedata.normalize("NFKD", text)
        text = _WHITESPACE_PATTERN.sub(" ", text)
        text = _NON_ASCII_PATTERN.sub("", text).strip()
        return text

    @staticmethod
    def _split_exact_nonexact(df: pd.DataFrame, hpo_term_col="HPO_Term"):
        if "category" not in df.columns:
            raise KeyError(
                f"[FATAL] 'category' missing; columns: {df.columns.tolist()}"
            )
        if hpo_term_col not in df.columns:
            raise KeyError(
                f"[FATAL] '{hpo_term_col}' missing; columns: {df.columns.tolist()}"
            )

        # only keep Abnormal rows
        df_ab = df[df["category"] == "Abnormal"]
        exact_df = df_ab.dropna(subset=[hpo_term_col]).copy()
        non_exact_df = df_ab[df_ab[hpo_term_col].isna()].copy()
        return exact_df, non_exact_df

    @staticmethod
    def _clean_and_parse(s: str):
        # Extracts and parses JSON from string
        try:
            m = _JSON_OBJECT_PATTERN.search(s)
            js_str = m.group(0) if m else s.strip()
            return json.loads(js_str)
        except Exception:
            return None

    @staticmethod
    def _extract_findings(response: str) -> list:
        # Extracts findings from LLM response
        if not response:
            return []
        parsed = RAGHPO._clean_and_parse(response)
        if not isinstance(parsed, dict):
            return []
        return parsed.get("phenotypes", [])

    @staticmethod
    def _validate_input(df: pd.DataFrame, clean: bool = True) -> pd.DataFrame:
        if "clinical_note" not in df.columns:
            raise KeyError("Missing required column: 'clinical_note'.")
        df = df.dropna(subset=["clinical_note"]).copy()
        df["clinical_note"] = df["clinical_note"].astype(str)
        # Keep the note as given: hit spans are offsets into it, not the cleaned text.
        df["source_note"] = df["clinical_note"]

        # Clean all clinical notes to prevent encoding-related bugs
        if clean:
            df["clinical_note"] = df["clinical_note"].apply(RAGHPO._clean_note)
        if "patient_id" not in df.columns:
            df = df.reset_index(drop=True)
            df["patient_id"] = df.index + 1
        else:
            df["patient_id"] = df["patient_id"].astype(int)
        return df

    def _generate_hpo_terms(
        self, df_row: pd.DataFrame, system_message: str
    ) -> pd.DataFrame:
        """
        Streamlined LLM + fallback logic with phrase normalization.
        """
        # 1. Extract & normalize inputs
        phrase = df_row["phrase"].iloc[0].strip()
        normalized = phrase.lower().replace("-", " ").strip()
        category = df_row["category"].iloc[0]
        original = df_row["original_sentence"].iloc[0]
        metadata_list = df_row["unique_metadata"].iloc[0] or []

        # 2. Build candidate list
        candidates = []
        seen = set()
        for m in metadata_list:
            term = m.get("phrase") or m.get("info")
            hp = m.get("hp_id")
            if term and hp and hp not in seen:
                candidates.append({"term": term, "id": hp})
                seen.add(hp)
        candidate_ids = {c["id"] for c in candidates}

        # 3. Call LLM and parse
        payload = json.dumps(
            {
                "phrase": normalized,
                "category": category,
                "original_sentence": original,
                "candidates": candidates,
            }
        )
        resp = self._llm_client.query(payload, system_message)
        hpo_id, reason, _ = self._parse_llm_mapping(resp, candidate_ids)

        # 4. Local fallback if needed
        if not hpo_id:
            cluster_idx = self._build_cluster_index(metadata_list)
            local_id = self._extract_hpo_term(normalized, metadata_list, cluster_idx)
            if local_id:
                hpo_id, reason = local_id, "fallback_local"

        # 5. Return unified record
        return pd.DataFrame(
            [
                {
                    "HPO_Terms": [{"phrase": phrase, "HPO_Term": hpo_id}],
                    "raw_llm_resp": resp,
                    "llm_parse_reason": reason,
                }
            ]
        )

    def _generate_hpo_terms_paper(
        self, df_row: pd.DataFrame, system_message: str
    ) -> pd.DataFrame:
        """Mapping step of the published pipeline (PoseyPod/RAG-HPO commit 25c1ea7).

        The candidates go to the LLM as plain text, and every HP ID in the reply is
        kept, joined by ", ". There is no local fallback.
        """
        phrase = df_row["phrase"].iloc[0]
        original = df_row["original_sentence"].iloc[0]
        metadata_list = df_row["unique_metadata"].iloc[0] or []

        context = "\n".join(
            f"- {m.get('phrase') or m.get('info')} ({m['hp_id']})"
            for m in metadata_list
            if m.get("hp_id")
        )
        message = (
            f"Query: {phrase}\n"
            f"Original Sentence: {original}\n"
            f"{_PAPER_CONTEXT_HEADER}\n"
            f"{context}"
        )
        resp = self._llm_client.query(message, system_message)

        ids = list(dict.fromkeys(_HP_ID_PATTERN.findall(resp or "")))
        if self._config.restrict_to_candidates:
            allowed = {m.get("hp_id") for m in metadata_list}
            ids = [i for i in ids if i in allowed]
        hpo_id = ", ".join(ids) or None

        return pd.DataFrame(
            [
                {
                    "HPO_Terms": [{"phrase": phrase, "HPO_Term": hpo_id}],
                    "raw_llm_resp": resp,
                    "llm_parse_reason": "ok" if ids else "no_hpo_found",
                }
            ]
        )

    @staticmethod
    def _exact_match_paper(phrase: str, metadata_list: list) -> str | None:
        """Local match of the published pipeline: the phrase, lower-cased and without
        punctuation, must equal one of its own retrieved candidates."""
        if not isinstance(metadata_list, list) or not metadata_list:
            return None
        cp = _paper_match_clean(phrase)
        if not cp:
            return None
        for m in metadata_list:
            term = m.get("phrase") or m.get("info")
            if term and _paper_match_clean(term) == cp:
                return m.get("hp_id")
        return None

    @staticmethod
    def _parse_llm_mapping(
        resp_text: str, candidate_ids: set
    ) -> tuple[str | None, str, dict | None]:
        """
        Simplified parsing: JSON → key lookup → regex fallback.
        """
        resp_text = resp_text or ""

        # 1. JSON parse (tolerates code fences / surrounding text)
        js = RAGHPO._clean_and_parse(resp_text)

        # 2. Look for an HPO ID in known keys
        if isinstance(js, dict):
            candidate = next(
                (
                    js[k].strip().strip('"')
                    for k in ("hpo_id", "HPO_ID", "hp_id", "id")
                    if isinstance(js.get(k), str)
                ),
                None,
            )
            if candidate:
                low = candidate.lower()
                if low in ("null", "no candidate fit"):
                    return None, "null_label", js
                if candidate in candidate_ids:
                    return candidate, "ok", js
                return candidate, "hp_not_in_candidates", js

        # 3. Regex fallback for HP:NNNNNNN
        for m in re.findall(r"(HP:\d{6,7})", resp_text):
            if m in candidate_ids:
                return m, "regex_fallback", None

        # 4. Nothing found
        return None, "no_hpo_found", None

    @staticmethod
    def _extract_hpo_term(
        phrase: str, metadata_list: list, cluster_index: defaultdict
    ) -> str | None:
        # Maps phenotype phrase to best HPO term using multiple strategies
        if not isinstance(metadata_list, list) or not metadata_list:
            return None
        cp = _clean_text(phrase)
        if not cp:
            return None
        toks = cp.split()
        sig = " ".join(sorted(toks))
        if sig in cluster_index and len(toks) in cluster_index[sig]:
            return cluster_index[sig][len(toks)][0]
        pairs = []
        for entry in metadata_list:
            for term, hp in RAGHPO._iter_term_hp(entry):
                ct = _clean_text(term)
                if ct:
                    pairs.append((ct, hp))
        pset = set(toks)
        for ct, hp in pairs:
            if set(ct.split()) == pset:
                return hp
        for ct, hp in pairs:
            if ct == cp:
                return hp
        if len(pset) > 1:
            for ct, hp in pairs:
                if re.search(rf"\b{re.escape(ct)}\b", cp):
                    return hp
        best_hp, best_score = None, 0
        for ct, hp in pairs:
            score = fuzz.token_sort_ratio(cp, ct)
            if score > best_score:
                best_hp, best_score = hp, score
        return best_hp if best_score >= 80 else None

    @staticmethod
    def _build_cluster_index(metadata_list) -> defaultdict:
        # Builds cluster index for bag-of-words matching
        idx = defaultdict(lambda: defaultdict(list))
        for entry in metadata_list:
            for term, hp in RAGHPO._iter_term_hp(entry):
                ct = _clean_text(term)
                if not ct:
                    continue
                toks = ct.split()
                sig = " ".join(sorted(toks))
                idx[sig][len(toks)].append(hp)
        return idx

    @staticmethod
    def _iter_term_hp(item):
        # Yields (term_text, hp_id) pairs from metadata entries
        if isinstance(item, str):
            try:
                d = json.loads(item)
            except Exception:
                return
        elif isinstance(item, dict):
            d = item
        else:
            return
        if "hp_id" in d:
            # vector-db docs use "info"; retrieved candidates use "phrase"
            term_text = d.get("info") or d.get("label") or d.get("phrase")
            hp = d["hp_id"]
            if hp and term_text:
                yield term_text, hp
            return
        for k, v in d.items():
            if isinstance(v, str) and v.startswith("HP:"):
                yield k, v

    def _process_row(
        self, clinical_note: str, system_message: str, source_note: str | None = None
    ) -> pd.DataFrame:
        """
        Extract findings from one note and retrieve their candidates.

        source_note:
            The note as the user passed it, which ``start``/``end`` of each finding
            refer to. Defaults to ``clinical_note``.
        """
        if source_note is None:
            source_note = clinical_note
        # Clean the clinical note before sending to the LLM
        if self._config.clean_notes:
            clinical_note = RAGHPO._clean_note(clinical_note)
        raw = self._llm_client.query(clinical_note, system_message)

        if self._config.variant == "paper":
            findings = self._extract_findings_paper(raw)
            if not findings:
                return pd.DataFrame(columns=_FINDING_COLS)
            df = self._process_findings(findings, clinical_note)
            self._add_spans(df, source_note)
            # the notebook embedded the phrase as written, then lower-cased it
            df["phrase"] = df["phrase"].str.lower()
            for col in _FINDING_COLS:
                if col not in df.columns:
                    df[col] = np.nan
            return df

        # Try to parse findings robustly
        findings = self._extract_findings(raw)
        # Sometimes LLMs return just a list
        if not findings:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    findings = parsed
            except Exception:
                pass

        # Last resort: pick out any dicts with 'phrase' and 'category' keys
        if not findings:
            findings = []

            def _parse_json_obj(s: str) -> dict | None:
                try:
                    return json.loads(s)
                except json.JSONDecodeError:
                    return None

            for m in re.findall(r"\{[^\}]*\}", raw or ""):
                d = _parse_json_obj(m)
                if d and "phrase" in d and "category" in d:
                    findings.append(d)

        findings = [
            f
            for f in findings
            if isinstance(f, dict) and f.get("category") == "Abnormal"
        ]
        if not findings:
            return pd.DataFrame(columns=_FINDING_COLS)

        df = self._process_findings(findings, clinical_note)
        self._add_spans(df, source_note)
        for col in _FINDING_COLS:
            if col not in df.columns:
                df[col] = np.nan
        return df

    @staticmethod
    def _add_spans(df: pd.DataFrame, note: str) -> None:
        """Add ``start``/``end`` columns: where each phrase occurs in ``note``."""
        if df.empty:
            df["start"] = pd.Series(dtype=object)
            df["end"] = pd.Series(dtype=object)
            return
        spans = locate_spans(note, df["phrase"].tolist())
        df["start"] = pd.Series([s[0] if s else None for s in spans], dtype=object)
        df["end"] = pd.Series([s[1] if s else None for s in spans], dtype=object)

    @staticmethod
    def _extract_findings_paper(response: str) -> list[dict]:
        """Parse the 2024 extraction prompt's reply: ``{"findings": ["...", ...]}``.

        As in the paper notebook, every finding is kept; the prompt already tells the
        LLM to leave out negatives, normal findings and family history.
        """
        if not response:
            return []
        text = response.replace("```", "")
        start, end = text.find("{"), text.rfind("}")
        data = None
        if start != -1 and end > start:
            try:
                data = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                data = None
        if isinstance(data, dict):
            items = data.get("findings", [])
        else:
            try:
                items = json.loads(text.strip())
            except json.JSONDecodeError:
                return []
        if not isinstance(items, list):
            return []

        findings = []
        for item in items:
            if isinstance(item, dict):
                item = next(
                    (
                        item[k]
                        for k in ("phrase", "finding", "term", "text")
                        if isinstance(item.get(k), str)
                    ),
                    None,
                )
            if isinstance(item, str) and item.strip():
                findings.append({"phrase": item, "category": "Abnormal"})
        return findings

    def _process_findings(
        self,
        findings,
        clinical_note: str,
        metric: str = "cosine",
        keep_top: int | None = None,
    ) -> pd.DataFrame:
        """
        Processes findings and returns DataFrame with phrase, category,
        metadata, sentence, patient_id.
        - keep_top: number of unique metadata entries to retrieve.
        """
        keep_top = keep_top or self._config.n_candidates
        sentences = [s.strip() for s in clinical_note.split(".") if s.strip()]
        rows = []

        for f in findings:
            phrase = f.get("phrase", "").strip()
            category = f.get("category", "")
            if not phrase:
                continue

            qv = self._embed_query(phrase, metric=metric)

            unique_metadata = self._collect_metadata_best(
                phrase=phrase,
                query_vec=qv,
                index=self._index,
                docs=self._docs,
                top_k=self._config.search_k,
                similarity_threshold=0.35,
                min_unique=keep_top,
                max_unique=keep_top,
                dedupe_by=self._config.dedupe_candidates_by,
            )

            # Find the best-matching sentence by word overlap
            fw = set(_WORD_PATTERN.findall(phrase.lower()))
            best_sent, best_score = None, 0
            for s in sentences:
                score = len(fw & set(_WORD_PATTERN.findall(s.lower())))
                if score > best_score:
                    best_score, best_sent = score, s

            rows.append(
                {
                    "phrase": phrase,
                    "category": category,
                    "unique_metadata": unique_metadata,
                    "original_sentence": best_sent,
                    "patient_id": f.get("patient_id"),
                }
            )

        return pd.DataFrame(rows)

    @staticmethod
    def _collect_metadata_best(
        phrase: str,
        query_vec: np.ndarray,
        index: faiss.Index,
        docs: list[dict[str, Any]],
        top_k: int = 500,
        similarity_threshold: float = 0.35,
        min_unique: int = 15,
        max_unique: int = 20,
        dedupe_by: str = "hp_id",
    ) -> list[dict[str, Any]]:
        """
        Single-pass hybrid retrieval: token overlap, threshold, fill to min_unique.

        dedupe_by="hp_id" keeps at most one phrase per HPO term; "phrase" keeps every
        distinct (phrase, HPO ID) pair, as the published pipeline did.
        """
        clean_tokens = set(_WORD_PATTERN.findall(phrase.lower()))
        dists, idxs = index.search(query_vec, top_k)
        sims, indices = dists[0], idxs[0]

        seen_hp = set()
        results = []

        for sim, idx in sorted(zip(sims, indices), key=lambda x: x[0], reverse=True):
            if len(results) >= max_unique:
                break
            if idx < 0:  # FAISS pads with -1 when fewer than top_k vectors
                continue
            doc = docs[idx]
            hp = doc.get("hp_id")
            info = doc.get("info", "") or ""
            key = (hp, info) if dedupe_by == "phrase" else hp
            if not hp or key in seen_hp:
                continue

            token_overlap = bool(
                clean_tokens & set(_WORD_PATTERN.findall(info.lower()))
            )

            # accept if token overlap, or above similarity threshold, or to reach min_unique
            if (
                token_overlap
                or sim >= similarity_threshold
                or len(results) < min_unique
            ):
                seen_hp.add(key)
                results.append(
                    {
                        "hp_id": hp,
                        "phrase": info,
                        "definition": doc.get("definition"),
                        "organ_system": doc.get("organ_system"),
                        "similarity": float(sim),
                    }
                )

        return results

    @staticmethod
    def _create_faiss_index(emb_matrix: np.ndarray, metric: str = "cosine"):
        # Build FAISS index for embeddings
        dim = emb_matrix.shape[1]
        if metric == "cosine":
            faiss.normalize_L2(emb_matrix)
            index = faiss.IndexFlatIP(dim)
        else:
            index = faiss.IndexFlatL2(dim)
        index.add(emb_matrix)
        return index

    @staticmethod
    def _load_vector_db(
        meta_path: Path, vec_path: Path
    ) -> tuple[list[HPODoc], NDArray[np.float32], str | None]:
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"{meta_path} not found. Compute embeddings first.")
        if not os.path.exists(vec_path):
            raise FileNotFoundError(f"{vec_path} not found. Compute embeddings first.")

        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                combined = json.load(f)
                constants = combined.get("constants", {})
                entries = combined.get("entries", [])
                variant = combined.get("variant")
        except Exception as e:
            raise IOError(
                f"Could not load {meta_path}. Please, compute embeddings before using HPO RAG"
            ) from e

        try:
            arr = np.load(vec_path)
            emb_matrix = np.ascontiguousarray(arr["emb"].astype(np.float32))
        except Exception as e:
            raise IOError(
                f"Could not load {vec_path}. Please, compute embeddings before using HPO RAG"
            ) from e

        if len(entries) != emb_matrix.shape[0]:
            logger.warning(
                "Metadata entries count and embedding rows mismatch (%d vs %d)",
                len(entries),
                emb_matrix.shape[0],
            )

        docs = []
        for entry, vec in zip(entries, emb_matrix):
            hp_id = entry.get("hp_id")
            const = constants.get(hp_id, {})
            docs.append(
                {
                    "hp_id": hp_id,
                    "info": entry.get("info"),
                    "lineage": const.get("lineage"),
                    "organ_system": const.get("organ_system"),
                    "direction": entry.get("direction"),
                    "depth": const.get("depth"),
                    "parent_count": const.get("parent_count"),
                    "child_count": const.get("child_count"),
                    "descendant_count": const.get("descendant_count"),
                    "embedding": vec,
                }
            )

        return docs, emb_matrix, variant
