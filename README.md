# RAG-HPO

**Extract Human Phenotype Ontology (HPO) terms from clinical notes with a large language model and retrieval-augmented generation.**

`rag_hpo` is a pip-installable Python package version of
[RAG-HPO](https://www.medrxiv.org/content/10.1101/2024.12.01.24318253v1), the method by
Brandon T. Garcia and colleagues (Posey Lab, Baylor College of Medicine). The original
was a Jupyter notebook. This package turns it into a library you can import and call
from scripts or pipelines. It adds a pluggable embedding backend, an LLM client for any
OpenAI-compatible endpoint, and checkpointing so long runs can resume.

RAG-HPO is not an LLM itself. It drives an LLM that you provide (local or hosted). The
model finds phenotype phrases in free text, and a vector index of the HPO grounds each
phrase to a real HPO ID.

> [!WARNING]
> **Protecting patient information is your responsibility.** Notes are sent to whatever
> LLM endpoint you configure. Always de-identify data before processing it, and only use
> hosted APIs that your institution allows for the data in question (HIPAA, GDPR, IRB
> requirements). Checkpoint files contain note text and must be protected the same way.

Pypi Package: https://pypi.org/project/RAG-HPO/

---

## How it works

```
clinical note ──► LLM: extract phrases ──► keep "Abnormal" ──► FAISS: top-15 HPO candidates
                                                                        │
                       ┌────────────── local match? (bag-of-words / exact / fuzzy ≥ 80)
                       │ yes                                            │ no
                       ▼                                                ▼
                   HPO ID  ◄──────────────────────────────  LLM: pick one candidate
                                                            (local fallback if it fails)
```

1. **Extract**: the LLM reads each note and returns phenotype phrases, each tagged
   `Abnormal`, `Normal`, `Family History`, `Other` or `Suspected`. Only `Abnormal`
   phrases go on to the next steps.
2. **Retrieve**: each phrase is embedded and matched against a FAISS index of every HPO
   label and synonym. The 15 most similar distinct terms become its candidates.
3. **Match locally**: phrases that match a candidate closely enough get an HPO ID
   without another LLM call.
4. **Map with the LLM**: for the remaining phrases, the LLM picks the best candidate,
   using the sentence the phrase came from as context.
5. **Compile**: results are grouped per patient.

## You need
- **The HPO ontology** in OBO format (`hp.obo`), from the
  [HPO release page](https://hpo.jax.org/data/ontology) or
  `https://purl.obolibrary.org/obo/hp.obo`.
- **An LLM endpoint** that speaks the OpenAI chat-completions API. The default is a local
  [Ollama](https://ollama.com) server. Groq, OpenAI, vLLM and LM Studio also work.

## Installation

The core package talks to any OpenAI-compatible LLM endpoint and stays lightweight.
Add the extra for the embedding backend you want (the Quickstart uses
`sentence-transformers`):

```bash
pip install "rag-hpo[sentence-transformers]"   # SapBERT via PyTorch (default in the examples)
pip install "rag-hpo[fastembed]"               # ONNX-based, no PyTorch, smaller install
pip install "rag-hpo[local-llm]"               # run a Hugging Face LLM in-process (LocalLLMClient)
pip install "rag-hpo[all]"                     # everything
```

Requires Python 3.11 or newer.

## Quickstart

```python
from pathlib import Path

import pronto

from rag_hpo.embedding_model import SentenceTransformerModel
from rag_hpo.llm_client import LLMClient
from rag_hpo.ontology import Ontology
from rag_hpo.rag_hpo import RAGHPO
from rag_hpo.hit import Hit

embedding_model = SentenceTransformerModel()  # SapBERT-based biomedical model
llm = LLMClient()  # Ollama at localhost:11434, model qwen3.5:4b

# One-time: build the HPO vector database (repeat when HPO releases a new version)
ontology = pronto.Ontology("hp.obo")
rag = RAGHPO.inti_and_create_embeddings(
    ontology,
    embedding_model,
    llm,
    hp_meta_file=Path("hpo_meta.json"),
    emb_file=Path("hpo_embedded.npz"),
)

# Later runs: load the existing database
rag = RAGHPO(embedding_model, llm, "hpo_meta.json", "hpo_embedded.npz")

results: dict[str, list[Hit]] = rag.extract(
    [
        "The patient has recurrent seizures and global developmental delay. Hearing is normal."
    ]
)

print(results["0"].hpo_id)
```

To process a CSV of notes, pass a DataFrame with a `clinical_note` column and,
optionally, a `patient_id` column:

```python
import pandas as pd

notes = pd.read_csv("notes.csv")  # columns: patient_id, clinical_note
results = rag.extract(notes, checkpoint_dir="checkpoints")
```

### Using a hosted LLM (Groq)

```python
import os

llm = LLMClient.groq(api_key=os.environ["GROQ_API_KEY"])  # llama-3.3-70b-versatile
```

`LLMClient.groq()` applies Groq's free-tier limits: 30 requests per minute and 500,000
tokens per day.

### Reproducing the published pipeline (`PipelineConfig.paper()`)

By default this package runs the July 2025 rewrite of the original notebook. The
numbers in Garcia et al., *Genome Medicine* 2025, were produced with the earlier
pipeline (PoseyPod/RAG-HPO, Dec 2024 – Apr 2025), which differs in its prompts,
embedding model, vector database, retrieval, local matching and mapping step.
`PipelineConfig.paper()` reproduces that pipeline:

| | `current()` (default) | `paper()` |
|---|---|---|
| Prompts | categorised phenotypes; JSON mapping (one ID or null) | 2024 prompts: `{"findings": [...]}`; free-text mapping |
| Vector database | label + synonyms, one row per path to the root | the paper's published phrase dictionary (58,558 phrases), one row per phrase |
| Retrieval | 500 nearest rows, 15 distinct HPO terms | 800 nearest rows, 20 distinct (phrase, ID) pairs; no BGE query prefix |
| Local matching | bag-of-words, substring, fuzzy ≥ 80 | exact match against the phrase's own candidates |
| Mapping output | one HPO ID | every HP ID in the reply (one `Hit` each) |
| Note cleaning | ASCII only | none |

```python
from rag_hpo.config import PipelineConfig
from rag_hpo.embedding_model import FastEmbedModel

config = PipelineConfig.paper()
embedding_model = FastEmbedModel("BAAI/bge-small-en-v1.5")
# The paper sent no response_format and used a low temperature (notebook default 0.2).
llm = LLMClient(model_name=..., endpoint=..., json_mode=False, temperature=0.2)

rag = RAGHPO.inti_and_create_embeddings(
    ontology, embedding_model, llm,
    hp_meta_file=Path("hpo_meta_paper.json"),
    emb_file=Path("hpo_embedded_paper.npz"),
    config=config,            # builds the database from the paper's dictionary
)
# later runs
rag = RAGHPO(embedding_model, llm, "hpo_meta_paper.json", "hpo_embedded_paper.npz",
             config=config)
```

Individual settings can be changed, e.g. `PipelineConfig.paper().with_(restrict_to_candidates=True)`
to drop returned IDs that were not among the candidates. Loading a database built for
the other variant logs a warning.

#### The paper's phrase dictionary

The vector database of the paper is published as Additional file 1 of the article
(`13073_2025_1521_MOESM1_ESM.csv`, 171 MB). It is licensed with the article under
CC BY-NC-ND 4.0, so it is not shipped with this package. On first use it is downloaded
from the publisher, checked against its SHA-256 checksum and cached in
`~/.cache/rag_hpo` (or `$RAG_HPO_CACHE`). Without internet access, download it
yourself and either pass its path (`dictionary="path/to/file.csv"`), set
`RAG_HPO_PAPER_DICTIONARY`, or copy it into the cache directory under its original name.

Only the `HP_ID` and `info` columns are read; the spreadsheet export also has blank
rows, lineage cells split across columns and lines, and 10 phrases lost as `#NAME?`,
which are skipped. The dictionary holds the HPO labels, synonyms and definitions of
that time, the LLM-generated phrases of `HPO_addons.csv` and a few hundred more. Some
of its IDs are obsolete in current HPO releases.

`dictionary=None` rebuilds a similar table from the ontology you pass plus the bundled
`HPO_addons.csv` (3,079 phrases, from PoseyPod/RAG-HPO, MIT licence).

## Output

`extract()` returns a `dict[str, list[Hit]]` where the key represents a patient.

```json
{
  "1": [
    {
      "phrase": "poor eye contact",
      "category": "Abnormal",
      "hpo_id": "HP:0000817"
    },
    {
      "phrase": "marked autistic behaviors",
      "category": "Abnormal",
      "hpo_id": "No Candidate Fit"
    }
  ]
}
```

`hpo_id` is an HPO ID such as `HP:0001250`, or the string `"No Candidate Fit"` if
nothing could be mapped. Patients with no abnormal findings are left out.

## Citation

If you use RAG-HPO in your work, please cite the original publication:

> Garcia BT, et al. *Improving Automated Deep Phenotyping Through Large Language Models
> Using Retrieval-Augmented Generation.* Genome Medicine (2025).
> [doi:10.1186/s13073-025-01521-w](https://doi.org/10.1186/s13073-025-01521-w)

## License

MIT. See [LICENSE](LICENSE). The original RAG-HPO is © 2024 Jennifer Posey Lab, Baylor
College of Medicine.
