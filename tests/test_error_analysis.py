"""devtools.error_analysis: blame decomposition, slices, split guard, probes isolation."""
from __future__ import annotations

import numpy as np
import pytest

from devtools import error_analysis as ea
from devtools.eval_data import load_corpus


@pytest.fixture
def model():
    from config.settings import settings
    from router import learned
    assert learned.load(settings.LEARNED_ROUTER_PATH)
    yield learned._model
    learned.reset()


def test_blame_sums_exactly_to_margin(model):
    from router.features import FEATURE_DIM, ROUTES
    rng = np.random.default_rng(0)
    x, mu = rng.normal(size=FEATURE_DIM).astype(np.float32), rng.normal(size=FEATURE_DIM).astype(np.float32)
    logits = model["W"] @ x + model["b"]
    b = ea.blame(x, "MATH", "SEARCH", mu)
    margin = logits[ROUTES.index("MATH")] - logits[ROUTES.index("SEARCH")]
    assert sum(b.values()) == pytest.approx(float(margin), rel=1e-4, abs=1e-3)
    assert {"embedding", "semantic_v2", "context", "flags", "length", "class prior"} <= set(b)


@pytest.mark.parametrize("entry,expected,absent", [
    ({"query": "and what if I pushed it?", "route": "CODING", "history": [{"role": "user", "content": "git"}]},
     {"multi_turn", "follow_up"}, {"url"}),
    ({"query": "summarise https://example.com", "route": "GENERAL"}, {"url", "short"}, {"multi_turn"}),
    ({"query": "who won the 2026 final?", "route": "SEARCH"}, {"numbers_not_math"}, set()),
    ({"query": "what is 2+2", "route": "MATH"}, set(), {"numbers_not_math"}),
    ({"query": "kal Ahmedabad me baarish hogi kya?", "route": "WEATHER"}, {"non_english"}, set()),
    ({"query": "tell me about the history of the Mughal empire", "route": "GENERAL"}, set(), {"non_english", "short"}),
])
def test_slices(entry, expected, absent):
    s = set(ea.slices_for(entry))
    assert expected <= s and not (absent & s)


def test_refuses_test_split():
    with pytest.raises(SystemExit):
        ea.select([], {}, "test", "synthetic")


def test_auto_source_needs_enough_real():
    corpus = [{"id": f"r{i}", "query": "q", "route": "GENERAL", "source": "observed"} for i in range(3)]
    corpus.append({"id": "s", "query": "q", "route": "GENERAL", "source": "hand"})
    splits = {e["id"]: "dev" for e in corpus}
    entries, label = ea.select(corpus, splits, "dev", "auto")
    assert "synthetic" in label and [e["id"] for e in entries] == ["s"]
    entries, label = ea.select(corpus, splits, "dev", "real")
    assert label.startswith("real-dev") and len(entries) == 3


def test_probes_are_valid_and_never_in_corpus():
    probes = ea.load_probes()
    assert len(probes) >= 30
    ids = [p["id"] for p in probes]
    assert len(ids) == len(set(ids)) and all(i.startswith("probe-") for i in ids)
    assert all(p["route"] in ea.ROUTES for p in probes)
    for p in probes:
        for m in p.get("history") or []:
            assert set(m) == {"role", "content"}
    corpus_q = {e["query"].strip().lower() for e in load_corpus()}
    assert not [p["query"] for p in probes if p["query"].strip().lower() in corpus_q]


def test_summary_and_grid():
    rows = [
        {"gold": "MATH", "pred": "MATH", "correct": True, "band": "HIGH", "slices": ["short"], "method": "learned"},
        {"gold": "SEARCH", "pred": "MATH", "correct": False, "band": "MEDIUM", "slices": ["numbers_not_math"],
         "method": "learned", "top2": ["MATH", "SEARCH"], "blame": {"flags": 0.7, "embedding": 0.1}},
        {"gold": "CODING", "pred": "GENERAL", "correct": False, "band": "HIGH", "slices": ["follow_up"],
         "method": "lock", "lock_rule": "x"},
    ]
    s = ea.summarise(rows)
    assert s["errors"] == 2 and s["confidently_wrong"] == 1 and s["gold_in_top2_of_errors"] == 1.0
    assert s["pushed_by"] == {"flags": 1, "lock": 1}
    grid = "\n".join(ea.confusion_grid(rows))
    assert "| MATH |" in grid and "**1**" in grid
