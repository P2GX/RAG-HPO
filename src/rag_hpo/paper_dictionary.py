"""The phrase dictionary published with the RAG-HPO paper (Additional file 1).

Garcia et al., Genome Medicine 2025, doi:10.1186/s13073-025-01521-w, Additional
file 1 "Vector database dictionary": every phrase of the vector database used for
the benchmark, with its HPO ID (58,568 phrase/ID pairs over 18,787 HPO terms).

The file is licensed with the article under CC BY-NC-ND 4.0, so it is not shipped
with this package. ``paper_dictionary_path()`` downloads it from the publisher on
first use and caches it; a copy you downloaded yourself can be given as a path or
with the ``RAG_HPO_PAPER_DICTIONARY`` environment variable.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

PAPER_DICTIONARY_URL = (
    "https://static-content.springer.com/esm/art%3A10.1186%2Fs13073-025-01521-w/"
    "MediaObjects/13073_2025_1521_MOESM1_ESM.csv"
)
PAPER_DICTIONARY_FILE = "13073_2025_1521_MOESM1_ESM.csv"
PAPER_DICTIONARY_SHA256 = (
    "c69f432178734f6a71bc9261aacfdc39eb4a7c7377096bda667a75c4c489782c"
)
ENV_PATH = "RAG_HPO_PAPER_DICTIONARY"
ENV_CACHE = "RAG_HPO_CACHE"

_HP_ID = re.compile(r"HP:\d{7}")
# Cells a spreadsheet replaced with an error value (e.g. phrases starting with "-")
_SPREADSHEET_ERROR = re.compile(r"#(?:NAME\?|VALUE!|REF!|N/A|DIV/0!|NUM!|NULL!)")


def cache_dir() -> Path:
    """``$RAG_HPO_CACHE``, else ``$XDG_CACHE_HOME/rag_hpo``, else ``~/.cache/rag_hpo``."""
    if os.environ.get(ENV_CACHE):
        return Path(os.environ[ENV_CACHE])
    base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(base) / "rag_hpo"


def paper_dictionary_path(
    path: Path | str | None = None, download: bool = True, timeout: float = 120.0
) -> Path:
    """Locate the paper's dictionary, downloading it once if needed.

    Looks at, in order: ``path``; ``$RAG_HPO_PAPER_DICTIONARY``; the cache
    directory (see ``cache_dir()``); then downloads it into the cache directory.
    """
    for candidate in (path, os.environ.get(ENV_PATH)):
        if candidate:
            p = Path(candidate).expanduser()
            if not p.is_file():
                raise FileNotFoundError(f"Paper dictionary not found at {p}")
            return p

    cached = cache_dir() / PAPER_DICTIONARY_FILE
    if cached.is_file():
        return cached
    if not download:
        raise FileNotFoundError(
            f"Paper dictionary not in {cached} and download=False. " + _MANUAL_HINT
        )
    _download(cached, timeout)
    return cached


_MANUAL_HINT = (
    "Download Additional file 1 of doi:10.1186/s13073-025-01521-w "
    f"({PAPER_DICTIONARY_URL}) and pass its path, set ${ENV_PATH}, or put it in "
    "the cache directory under its original file name."
)


def _download(target: Path, timeout: float) -> None:
    import requests

    target.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading the RAG-HPO paper dictionary to %s", target)
    sha = hashlib.sha256()
    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part")
    try:
        with (
            os.fdopen(fd, "wb") as out,
            requests.get(PAPER_DICTIONARY_URL, stream=True, timeout=timeout) as resp,
        ):
            resp.raise_for_status()
            for chunk in resp.iter_content(chunk_size=1 << 20):
                out.write(chunk)
                sha.update(chunk)
        if sha.hexdigest() != PAPER_DICTIONARY_SHA256:
            raise RuntimeError(
                "The downloaded paper dictionary has an unexpected checksum "
                f"({sha.hexdigest()}); the publisher may have changed the file. "
                + _MANUAL_HINT
            )
        os.replace(tmp, target)
    except Exception as e:
        Path(tmp).unlink(missing_ok=True)
        if isinstance(e, RuntimeError):
            raise
        raise RuntimeError(
            f"Could not download the paper dictionary: {e}. " + _MANUAL_HINT
        ) from e


def load_paper_dictionary(path: Path | str | None = None) -> pd.DataFrame:
    """Read the paper's dictionary into a frame with columns ``hp_id`` and ``phrase``.

    The published CSV was saved from a spreadsheet: long lineage cells spill into
    extra columns and onto continuation lines, and there are blank rows. Only rows
    whose first cell is an HPO ID are read; their ``info`` cell is the phrase, used
    as is (it is already lower-cased). Spreadsheet error values (10 ``#NAME?``
    cells, phrases lost in the export) and duplicate pairs are dropped.
    """
    path = paper_dictionary_path(path) if path is None else Path(path)
    csv.field_size_limit(min(sys.maxsize, 2**31 - 1))

    rows, seen, dropped = [], set(), 0
    with open(path, encoding="utf-8", newline="") as f:
        for rec in csv.reader(f):
            if len(rec) < 2 or not _HP_ID.fullmatch(rec[0].strip()):
                continue
            hp_id, phrase = rec[0].strip(), rec[1]
            if not phrase.strip() or _SPREADSHEET_ERROR.fullmatch(phrase.strip()):
                dropped += 1
                continue
            if (hp_id, phrase) in seen:
                continue
            seen.add((hp_id, phrase))
            rows.append((hp_id, phrase))

    if not rows:
        raise ValueError(f"No HPO phrase rows found in {path}")
    logger.info(
        "Paper dictionary: %d phrases for %d HPO terms (%d unusable cells dropped)",
        len(rows),
        len({h for h, _ in rows}),
        dropped,
    )
    return pd.DataFrame(rows, columns=["hp_id", "phrase"])
