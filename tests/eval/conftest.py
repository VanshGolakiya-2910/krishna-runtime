from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from config.settings import settings

CORPUS_DIR = Path(__file__).parent / "corpus"


def _load_corpus() -> list[dict]:
    entries: list[dict] = []
    for f in sorted(CORPUS_DIR.glob("*.yaml")):
        with f.open() as fh:
            data = yaml.safe_load(fh) or []
            entries.extend(data)
    return entries


@pytest.fixture(scope="session", autouse=True)
def _init_embeddings():
    if settings.SEMANTIC_V2_ENABLED:
        from router.embeddings import init
        init(settings.EMBEDDING_MODEL)
    if settings.RERANKER_ENABLED:
        from router.reranker import init as reranker_init
        reranker_init(settings.RERANKER_MODEL)


@pytest.fixture(scope="session")
def corpus() -> list[dict]:
    entries = _load_corpus()
    ids = [e["id"] for e in entries]
    dupes = [i for i in ids if ids.count(i) > 1]
    assert not dupes, f"Duplicate corpus IDs: {set(dupes)}"
    assert len(entries) >= 450, f"Corpus too small: {len(entries)} < 450"
    return entries
