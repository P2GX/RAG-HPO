"""Spans of hits: where in the note each extracted phrase was found."""

import pandas as pd

from rag_hpo.config import PipelineConfig
from rag_hpo.hit import Hit
from rag_hpo.rag_hpo import RAGHPO
from rag_hpo.span import find_span, locate_spans

from test_paper_mode import FakeLLM, HashEmbedding, _paper_rag, addons, ontology  # noqa: F401


def _text(note, span):
    return None if span is None else note[span[0] : span[1]]


# --- matcher -----------------------------------------------------------------------


def test_exact_and_case_insensitive():
    note = "Patient has Muscle weakness and ataxia."
    assert _text(note, find_span(note, "Muscle weakness")) == "Muscle weakness"
    assert _text(note, find_span(note, "muscle weakness")) == "Muscle weakness"
    assert _text(note, find_span(note, "Ataxia")) == "ataxia"


def test_normalized_punctuation_spacing_accents():
    note = "Recurrent tonic-clonic  seizures; café-au-lait   spots."
    assert _text(note, find_span(note, "tonic clonic seizures")) == (
        "tonic-clonic  seizures"
    )
    assert _text(note, find_span(note, "cafe au lait spots")) == (
        "café-au-lait   spots"
    )


def test_fuzzy_snaps_to_words_and_paraphrase_gives_none():
    note = "On exam there was marked hypotonia of the trunk."
    # one-letter typo by the LLM
    assert _text(note, find_span(note, "hypotonia of the trnk")) == (
        "hypotonia of the trunk"
    )
    assert find_span(note, "hypotonia of the trnk", fuzzy_cutoff=None) is None
    assert find_span(note, "developmental delay") is None


def test_prefers_word_boundaries():
    note = "No nonataxia was seen, but ataxia was."
    assert find_span(note, "ataxia") == (
        note.index(" ataxia") + 1,
        note.index(" ataxia") + 7,
    )


def test_repeated_and_nested_phrases():
    note = "Recurrent generalized seizures. Later seizures stopped. Seizures again."
    spans = locate_spans(
        note, ["seizures", "recurrent generalized seizures", "seizures"]
    )
    assert _text(note, spans[1]) == "Recurrent generalized seizures"
    # the short phrase avoids the long one's occurrence; repeats get distinct spans
    assert spans[0] == (note.index("seizures stopped"), note.index(" stopped"))
    assert spans[2] == (note.index("Seizures again"), note.index(" again"))


def test_hit_defaults_are_backwards_compatible():
    h = Hit(phrase="x", category="Abnormal", hpo_id="HP:0000001")
    assert (h.start, h.end, h.has_span) == (None, None, False)


# --- pipeline ----------------------------------------------------------------------


def test_spans_refer_to_uncleaned_note(ontology, tmp_path):  # noqa: F811
    # clean_notes=True: the LLM sees "Muscle weakness ..." without the non-ASCII
    # characters and with whitespace collapsed; the span must index the original.
    llm = FakeLLM(
        '{"phenotypes": [{"phrase": "muscle weakness", "category": "Abnormal"},'
        ' {"phrase": "Seizures", "category": "Abnormal"},'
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
    note = "Pt. (≥3 y)  has\n\nMuscle   weakness. Seizures. Hearing is normal."
    hits = rag.extract([note])[1]
    assert "≥" not in llm.calls[0][1]  # the LLM saw the cleaned note
    got = {h.phrase: (h.hpo_id, note[h.start : h.end]) for h in hits}
    assert got == {
        "muscle weakness": ("HP:0001324", "Muscle   weakness"),
        "Seizures": ("HP:0001250", "Seizures"),
    }


def test_paper_mode_spans_and_multi_id(ontology, addons, tmp_path):  # noqa: F811
    llm = FakeLLM(
        extract_reply='{"findings": ["Seizures", "recurrent generalized tonic-clonic seizures"]}',
        map_reply="HP:0002069 (Bilateral tonic-clonic seizure); see also HP:0001250",
    )
    rag = _paper_rag(ontology, addons, tmp_path, llm)
    note = "Now recurrent generalized tonic-clonic seizures occur weekly. Seizures since infancy."
    hits = rag.extract([note])[1]
    spans = {(h.phrase, h.hpo_id): note[h.start : h.end] for h in hits}
    assert spans == {
        # the phrase was lower-cased by the paper pipeline, the span still points at the note
        ("seizures", "HP:0001250"): "Seizures",
        ("recurrent generalized tonic-clonic seizures", "HP:0002069"): (
            "recurrent generalized tonic-clonic seizures"
        ),
        ("recurrent generalized tonic-clonic seizures", "HP:0001250"): (
            "recurrent generalized tonic-clonic seizures"
        ),
    }
    short = next(h for h in hits if h.phrase == "seizures")
    assert short.start == note.index("Seizures since")


def test_unlocatable_phrase_has_no_span(ontology, tmp_path):  # noqa: F811
    llm = FakeLLM(
        '{"phenotypes": [{"phrase": "muscle weakness", "category": "Abnormal"}]}',
        '{"hpo_id": null}',
    )
    rag = RAGHPO.inti_and_create_embeddings(
        ontology,
        HashEmbedding(),
        llm,
        hp_meta_file=tmp_path / "meta.json",
        emb_file=tmp_path / "emb.npz",
    )
    [hit] = rag.extract(["The child is floppy and tires quickly."])[1]
    assert hit.hpo_id == "HP:0001324"
    assert (hit.start, hit.end, hit.has_span) == (None, None, False)


def test_resume_from_pre_span_checkpoint(ontology, tmp_path):  # noqa: F811
    # A checkpoint written before spans existed: no source_note, no start/end.
    llm = FakeLLM(
        '{"phenotypes": [{"phrase": "muscle weakness", "category": "Abnormal"}]}',
        '{"hpo_id": null}',
    )
    rag = RAGHPO.inti_and_create_embeddings(
        ontology,
        HashEmbedding(),
        llm,
        hp_meta_file=tmp_path / "meta.json",
        emb_file=tmp_path / "emb.npz",
        config=PipelineConfig.current(),
    )
    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    pd.DataFrame({"clinical_note": ["Muscle weakness."], "patient_id": [7]}).to_pickle(
        ckpt / "input.pkl"
    )
    [hit] = rag.extract_from_checkpoint(ckpt)[7]
    assert (hit.hpo_id, hit.start, hit.end) == ("HP:0001324", 0, 15)
