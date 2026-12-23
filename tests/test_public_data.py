"""devtools/public_data.py: merge validation, label loading, agreement maths (no downloads)."""
from __future__ import annotations

import json

import pytest

from devtools import public_data as pd


def _w(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


@pytest.fixture
def tmpdata(tmp_path, monkeypatch):
    monkeypatch.setattr(pd, "POOL", tmp_path / "pool.jsonl")
    monkeypatch.setattr(pd, "LABELS", tmp_path / "labels.jsonl")
    monkeypatch.setattr(pd, "BATCH_DIR", tmp_path / "batches")
    (tmp_path / "batches").mkdir()
    _w(tmp_path / "pool.jsonl", [
        {"id": "pub-a", "source": "wildchat", "query": "write a sonnet about rain", "history": []},
        {"id": "pub-b", "source": "oasst2", "query": "who won the match yesterday", "history": []},
        {"id": "pub-c", "source": "wildchat", "query": "привет", "history": []},
    ])
    _w(tmp_path / "batches" / "batch-000.jsonl", [{"id": i, "q": "", "ctx": ""} for i in ("pub-a", "pub-b", "pub-c")])
    return tmp_path


def test_merge_and_load(tmpdata):
    _w(tmpdata / "batches" / "labels-000.jsonl", [
        {"id": "pub-a", "task": "CREATIVE", "live": "none"},
        {"id": "pub-b", "task": "GENERAL", "live": "web"},
        {"id": "pub-c", "skip": True, "why": "non-English"},
    ])
    added, problems = pd.merge()
    assert (added, problems) == (3, [])
    assert pd.merge() == (0, [])                                   # idempotent
    got = {e["id"]: e for e in pd.load_public(guard=False)}
    assert set(got) == {"pub-a", "pub-b"}                          # skip excluded
    assert got["pub-b"]["route"] == "SEARCH" and got["pub-b"]["live"] == "web"
    assert got["pub-a"]["live"] is None


@pytest.mark.parametrize("rows", [
    [{"id": "pub-a", "task": "CREATIVE", "live": "none"}, {"id": "pub-b", "task": "GENERAL", "live": "web"}],  # short
    [{"id": "pub-b", "task": "CREATIVE", "live": "none"}, {"id": "pub-a", "task": "GENERAL", "live": "web"},
     {"id": "pub-c", "skip": True}],                                                                          # order
    [{"id": "pub-a", "task": "SEARCH", "live": "none"}, {"id": "pub-b", "task": "GENERAL", "live": "web"},
     {"id": "pub-c", "skip": True}],                                                                          # label
])
def test_merge_rejects_mismatched_files(tmpdata, rows):
    _w(tmpdata / "batches" / "labels-000.jsonl", rows)
    added, problems = pd.merge()
    assert added == 0 and len(problems) == 1


def test_kappa():
    assert pd._kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert pd._kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == pytest.approx(0.0)
