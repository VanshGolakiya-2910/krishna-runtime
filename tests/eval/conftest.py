from __future__ import annotations

import pytest

from config.settings import settings
from devtools.eval_data import load_corpus as _load_corpus

@pytest.fixture(scope="session", autouse=True)
def _init_embeddings():
    if settings.SEMANTIC_V2_ENABLED or settings.LEARNED_ROUTER_ENABLED:
        from router.embeddings import init
        init(settings.EMBEDDING_MODEL)
    if settings.LEARNED_ROUTER_ENABLED:
        from router import learned
        assert learned.load(settings.LEARNED_ROUTER_PATH), "LEARNED_ROUTER_ENABLED but model failed to load"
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


def pytest_collection_modifyitems(items):
    """Run the accuracy eval before the regression gate.

    Files run alphabetically, so test_no_regression.py would otherwise gate on the
    *previous* run's report.
    """
    items.sort(key=lambda item: "test_no_regression" in item.nodeid)
