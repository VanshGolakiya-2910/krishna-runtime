"""data/router/ generated training set: schema, labels, legacy mapping, leakage guard (exact)."""
from __future__ import annotations

from collections import Counter

import pytest

from devtools import train_data as td
from devtools.eval_data import normalize


def test_all_files_parse_with_valid_labels():
    entries = td.load_raw()
    assert len(entries) >= 900
    assert {e["task"] for e in entries} == set(td.TASKS)
    assert {e["live"] for e in entries} == set(td.LIVE)
    for e in entries:
        if e["history"]:
            roles = [m["role"] for m in e["history"]]
            assert roles[0] == "user" and roles[-1] == "assistant"
            assert all(a != b for a, b in zip(roles, roles[1:])), e["id"]


def test_balanced_enough():
    c = Counter(e["task"] for e in td.load_raw())
    assert min(c.values()) >= 100, c
    assert sum(e["live"] is not None for e in td.load_raw()) >= 150


@pytest.mark.parametrize("task,live,route", [
    ("GENERAL", "web", "SEARCH"), ("GENERAL", "weather", "WEATHER"), ("GENERAL", None, "GENERAL"),
    ("CODING", "web", "CODING"), ("MATH", None, "MATH"),
])
def test_legacy_route(task, live, route):
    assert td.legacy_route(task, live) == route


def test_no_exact_copies_of_eval_material():
    """Cheap superset check (whole corpus + probes, no embedding splits). The near-duplicate
    guard (cosine) runs in `python -m devtools.train_data` and in load_generated()."""
    from devtools.eval_data import load_corpus
    held = {normalize(e["query"]) for e in [*load_corpus(), *td.load_probes()] if not e.get("history")}
    copies = [e["query"] for e in td.load_raw() if not e["history"] and normalize(e["query"]) in held]
    assert len(copies) <= 3, copies          # the few that exist are dropped by the guard at load


def test_parse_rejects_bad_labels(tmp_path):
    f = tmp_path / "bad.yaml"
    f.write_text("task: CODING\nitems:\n  - {q: 'x', l: tomorrow}\n")
    with pytest.raises(ValueError, match="live"):
        td.parse_file(f)
    f.write_text("task: SEARCH\nitems:\n  - 'x'\n")
    with pytest.raises(ValueError, match="task"):
        td.parse_file(f)
    f.write_text("task: CODING\nitems:\n  - {q: 'x', h: ['only a user turn']}\n")
    with pytest.raises(ValueError, match="history"):
        td.parse_file(f)
