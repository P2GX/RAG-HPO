"""Offline tests for PipelineConfig.paper(): no network, no real models."""

import json
import logging
import zlib

import numpy as np
import pandas as pd
import pronto
import pytest

from rag_hpo.config import PipelineConfig
from rag_hpo.constants import PAPER_PROMPTS, PROMPTS
from rag_hpo.embedding_model import EmbeddingModel
from rag_hpo import paper_dictionary as pd_mod
from rag_hpo.llm_client import ILLMClient
from rag_hpo.paper_dictionary import load_paper_dictionary
from rag_hpo.rag_hpo import RAGHPO

OBO = """format-version: 1.2
ontology: hp

[Term]
id: HP:0000001
name: All

[Term]
id: HP:0000118
name: Phenotypic abnormality
is_a: HP:0000001 ! All

[Term]
id: HP:0000707
name: Abnormality of the nervous system
is_a: HP:0000118 ! Phenotypic abnormality

[Term]
id: HP:0012638
name: Abnormality of nervous system physiology
is_a: HP:0000707 ! Abnormality of the nervous system

[Term]
id: HP:0001250
name: Seizure
def: "An intermittent abnormality of nervous system physiology." []
synonym: "Seizures" EXACT []
synonym: "Epileptic seizure (finding)" EXACT []
is_a: HP:0012638 ! Abnormality of nervous system physiology
is_a: HP:0000707 ! Abnormality of the nervous system

[Term]
id: HP:0002069
name: Bilateral tonic-clonic seizure
synonym: "Generalized tonic-clonic seizures" EXACT []
is_a: HP:0001250 ! Seizure

[Term]
id: HP:0001324
name: Muscle weakness
is_a: HP:0000118 ! Phenotypic abnormality

[Term]
id: HP:0001251
name: obsolete Ataxia
is_obsolete: true
"""


class HashEmbedding(EmbeddingModel):
    """Bag-of-words hashing; deterministic. Query encoder is a trap for paper mode."""

    def __init__(self):
        super().__init__("hash-test")

    def encode(self, texts, batch_size=64):
        texts = self._as_list(texts)
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for r, t in enumerate(texts):
            for w in t.lower().replace("-", " ").split():
                out[r, zlib.crc32(w.encode()) % 64] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)

    def encode_queries(self, texts, batch_size=64):
        self.query_encoder_used = True
        return self.encode(texts, batch_size)

    @property
    def dim(self):
        return 64


class FakeLLM(ILLMClient):
    def __init__(self, extract_reply: str, map_reply: str):
        self.extract_reply = extract_reply
        self.map_reply = map_reply
        self.calls: list[tuple[str, str]] = []

    def query(self, user_input, system_message):
        self.calls.append((system_message, user_input))
        if system_message in (
            PAPER_PROMPTS["system_message_I"],
            PROMPTS["system_message_I"],
        ):
            return self.extract_reply
        return self.map_reply


@pytest.fixture
def ontology(tmp_path):
    p = tmp_path / "hp.obo"
    p.write_text(OBO, encoding="utf-8")
    return pronto.Ontology(str(p))


@pytest.fixture
def addons(tmp_path):
    p = tmp_path / "addons.csv"
    pd.DataFrame(
        {"HP_ID": ["HP:0001324"], "info": ["Reduced Muscle Strength (clinical)"]}
    ).to_csv(p, index=False)
    return p


def _paper_rag(ontology, addons, tmp_path, llm, config=None, dictionary=None):
    return RAGHPO.inti_and_create_embeddings(
        ontology,
        HashEmbedding(),
        llm,
        hp_meta_file=tmp_path / "meta.json",
        emb_file=tmp_path / "emb.npz",
        config=config or PipelineConfig.paper(),
        dictionary=dictionary,
        addons_csv=addons,
    )


def test_paper_vector_db(ontology, addons, tmp_path):
    _paper_rag(ontology, addons, tmp_path, FakeLLM("", ""))
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["variant"] == "paper"
    assert meta["phrase_source"] == "ontology+addons"
    pairs = [(e["hp_id"], e["info"]) for e in meta["entries"]]
    # one row per phrase, although HP:0001250 has two paths to the root
    assert len(pairs) == len(set(pairs))
    infos = {e["info"] for e in meta["entries"] if e["hp_id"] == "HP:0001250"}
    assert (
        infos
        == {
            "seizure",
            "seizures",
            "epileptic seizure (finding)",  # parentheses kept, as in the published dictionary
            "an intermittent abnormality of nervous system physiology.",
        }
    )
    # add-on phrase included, obsolete term skipped
    assert ("HP:0001324", "reduced muscle strength (clinical)") in pairs
    assert not any(hp == "HP:0001251" for hp, _ in pairs)
    assert np.load(tmp_path / "emb.npz")["emb"].shape[0] == len(pairs)


def test_paper_extract(ontology, addons, tmp_path):
    llm = FakeLLM(
        extract_reply='```json\n{"findings": ["Seizures", "recurrent generalized tonic-clonic seizures"]}\n```',
        map_reply="HP:0002069 (Bilateral tonic-clonic seizure); see also HP:0001250",
    )
    rag = _paper_rag(ontology, addons, tmp_path, llm)
    note = "The boy has had Seizures since infancy. Now recurrent generalized tonic-clonic seizures occur weekly."
    hits = rag.extract([note])[1]

    # exact match: "seizures" never reaches the mapping LLM
    by_phrase = {}
    for h in hits:
        by_phrase.setdefault(h.phrase, []).append(h.hpo_id)
    assert by_phrase["seizures"] == ["HP:0001250"]
    # every HP ID in the mapping reply is kept
    assert by_phrase["recurrent generalized tonic-clonic seizures"] == [
        "HP:0002069",
        "HP:0001250",
    ]

    # note sent uncleaned, with the 2024 prompts
    assert llm.calls[0] == (PAPER_PROMPTS["system_message_I"], note)
    map_calls = [c for c in llm.calls if c[0] == PAPER_PROMPTS["system_message_II"]]
    assert len(map_calls) == 1
    msg = map_calls[0][1]
    assert msg.startswith(
        "Query: recurrent generalized tonic-clonic seizures\n"
        "Original Sentence: Now recurrent generalized tonic-clonic seizures occur weekly\n"
        "Context: The following related information is available to assist in "
        "determining the appropriate HPO terms:\n- "
    )
    assert "- generalized tonic-clonic seizures (HP:0002069)" in msg
    # candidates are (phrase, ID) pairs, so one term may appear with several phrases
    assert msg.count("(HP:0001250)") > 1
    # paper embedded queries without the BGE query prefix
    assert not getattr(rag._embedding_model, "query_encoder_used", False)


def test_paper_restrict_and_no_id(ontology, addons, tmp_path):
    llm = FakeLLM(
        extract_reply='{"findings": ["fits of shaking"]}', map_reply="HP:9999999"
    )
    config = PipelineConfig.paper().with_(restrict_to_candidates=True)
    rag = _paper_rag(ontology, addons, tmp_path, llm, config)
    hits = rag.extract(["Fits of shaking."])[1]
    assert [h.hpo_id for h in hits] == ["No Candidate Fit"]


def test_variant_mismatch_warns(ontology, addons, tmp_path, caplog):
    _paper_rag(ontology, addons, tmp_path, FakeLLM("", ""))
    llm = FakeLLM(
        '{"phenotypes": [{"phrase": "seizures", "category": "Abnormal"}]}',
        '{"hpo_id": null}',
    )
    rag = RAGHPO(HashEmbedding(), llm, tmp_path / "meta.json", tmp_path / "emb.npz")
    with caplog.at_level(logging.WARNING):
        hits = rag.extract(["Seizures."])[1]
    assert "built with variant 'paper'" in caplog.text
    assert [h.hpo_id for h in hits] == ["HP:0001250"]


def test_current_mode_unchanged(ontology, tmp_path):
    llm = FakeLLM(
        '{"phenotypes": [{"phrase": "muscle weakness", "category": "Abnormal"},'
        ' {"phrase": "normal hearing", "category": "Normal"}]}',
        '{"hpo_id": null}',
    )
    rag = RAGHPO.inti_and_create_embeddings(
        ontology,
        HashEmbedding(),
        llm,
        hp_meta_file=tmp_path / "meta.json",
        emb_file=tmp_path / "emb.npz",
    )
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["variant"] == "current"
    # current builder still repeats phrases per path to the root
    seizure_rows = [e for e in meta["entries"] if e["info"] == "seizure"]
    assert len(seizure_rows) == 2
    hits = rag.extract(["Muscle weakness. Hearing is normal."])[1]
    assert [(h.phrase, h.hpo_id) for h in hits] == [("muscle weakness", "HP:0001324")]
    assert llm.calls[0][0] == PROMPTS["system_message_I"]
    assert rag._embedding_model.query_encoder_used


# --- published dictionary (Additional file 1) ------------------------------------

PAD = "," * 154
PUBLISHED_CSV = (
    f"HP_ID,info,lineage,{PAD}\n"
    f"HP:0001250,seizure,Seizure (HP:0001250) -> All (HP:0000001),{PAD}\n"
    f"HP:0001250,fits,Seizure (HP:0001250) -> All (HP:0000001),{PAD}\n"
    f'HP:0001250,"epileptic attack, generalized",Seizure (HP:0001250),{PAD}\n'
    f"HP:0001250,fits,Seizure (HP:0001250) -> All (HP:0000001),{PAD}\n"
    f",,,{PAD}\n"
    f"HP:0002069,#NAME?,Bilateral (HP:0002069),{PAD}\n"
    f"x morphology (HP:0005918) -> Abnormal finger (HP:0001167),{PAD},\n"
    f"HP:0002069,generalised convulsions,Bilateral (HP:0002069),{PAD}\n"
    f"HP:0099999,a term this ontology lacks,X (HP:0099999),{PAD}\n"
)


@pytest.fixture
def published(tmp_path):
    p = tmp_path / "MOESM1.csv"
    p.write_text(PUBLISHED_CSV, encoding="utf-8")
    return p


def test_load_paper_dictionary(published):
    df = load_paper_dictionary(published)
    assert list(map(tuple, df.to_numpy())) == [
        ("HP:0001250", "seizure"),
        ("HP:0001250", "fits"),
        ("HP:0001250", "epileptic attack, generalized"),
        ("HP:0002069", "generalised convulsions"),
        ("HP:0099999", "a term this ontology lacks"),
    ]


def test_build_from_published_dictionary(ontology, published, tmp_path):
    llm = FakeLLM('{"findings": ["fits"]}', "")
    rag = _paper_rag(ontology, None, tmp_path, llm, dictionary=published)
    meta = json.loads((tmp_path / "meta.json").read_text())
    assert meta["phrase_source"] == "paper_dictionary"
    assert [(e["hp_id"], e["info"]) for e in meta["entries"]] == list(
        map(tuple, load_paper_dictionary(published).to_numpy())
    )
    assert meta["constants"]["HP:0001250"]["definition"].startswith("An intermittent")
    assert meta["constants"]["HP:0099999"]["lineage"] == ""
    # exact match against a dictionary phrase, no mapping call
    assert [h.hpo_id for h in rag.extract(["Fits."])[1]] == ["HP:0001250"]
    assert len(llm.calls) == 1


def test_dictionary_path_lookup(published, tmp_path, monkeypatch):
    monkeypatch.setenv(pd_mod.ENV_CACHE, str(tmp_path / "cache"))
    monkeypatch.delenv(pd_mod.ENV_PATH, raising=False)
    with pytest.raises(FileNotFoundError, match="download=False"):
        pd_mod.paper_dictionary_path(download=False)
    assert pd_mod.paper_dictionary_path(published) == published
    monkeypatch.setenv(pd_mod.ENV_PATH, str(published))
    assert pd_mod.paper_dictionary_path() == published
    monkeypatch.delenv(pd_mod.ENV_PATH)
    cached = tmp_path / "cache" / pd_mod.PAPER_DICTIONARY_FILE
    cached.parent.mkdir()
    cached.write_text(PUBLISHED_CSV)
    assert pd_mod.paper_dictionary_path(download=False) == cached


class _FakeResponse:
    def __init__(self, body: bytes):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield self.body


def test_download_checks_checksum(tmp_path, monkeypatch):
    import hashlib

    import requests

    body = PUBLISHED_CSV.encode()
    monkeypatch.setenv(pd_mod.ENV_CACHE, str(tmp_path / "cache"))
    monkeypatch.delenv(pd_mod.ENV_PATH, raising=False)
    monkeypatch.setattr(requests, "get", lambda *a, **k: _FakeResponse(body))

    with pytest.raises(RuntimeError, match="unexpected checksum"):
        pd_mod.paper_dictionary_path()
    assert not any((tmp_path / "cache").iterdir())  # no partial file left

    monkeypatch.setattr(
        pd_mod, "PAPER_DICTIONARY_SHA256", hashlib.sha256(body).hexdigest()
    )
    path = pd_mod.paper_dictionary_path()
    assert path.read_bytes() == body
