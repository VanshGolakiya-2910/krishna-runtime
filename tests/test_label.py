"""devtools.label: chat-export / trace-log import and accept (phase 5.0 labelling flow)."""
from __future__ import annotations

import json

import pytest
import yaml

from devtools import label
from devtools.eval_data import entry_body, is_real


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(label, "LABEL_DIR", tmp_path / "labelling")
    monkeypatch.setattr(label, "OBSERVED", tmp_path / "observed.yaml")
    monkeypatch.setattr(label, "load_corpus", lambda: [{"id": "c1", "query": "already in the corpus", "route": "GENERAL"}])

    async def fake_predict(turns):
        for t in turns:
            t["predicted"], t["confidence"] = "GENERAL", 0.5
    monkeypatch.setattr(label, "_predict", fake_predict)
    return tmp_path


def _log(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def test_import_traces_last_record_wins_and_filters(dirs):
    log = dirs / "traces.ndjson"
    _log(log, [
        {"id": "a", "query": "how do I rebase?", "final_route": "CODING"},
        {"id": "a", "query": "how do I rebase?", "final_route": "CODING", "execution": {}},     # 2nd write, same id
        {"id": "b", "query": "and what if I already pushed it?", "final_route": "GENERAL",
         "history": ["how do I rebase?"]},                                                    # old string history
        {"id": "c", "query": "<<KRISHNA:TITLE>> make a title", "final_route": "TITLE"},
        {"id": "d", "query": "Already in the corpus!", "final_route": "GENERAL"},             # normalised dup
        {"id": "e", "query_preview": "no full query", "final_route": "GENERAL"},
        {"id": "f", "query": "/model:x hi", "final_route": "OVERRIDE"},
    ])
    log.write_text(log.read_text() + "garbage line\n")
    turns = label.extract_trace_turns(log)
    assert [t["query"] for t in turns] == ["how do I rebase?", "and what if I already pushed it?"]
    assert turns[1]["history"] == [{"role": "user", "content": "how do I rebase?"}]


def test_import_traces_writes_new_file_each_run(dirs):
    log = dirs / "traces.ndjson"
    _log(log, [{"id": "a", "query": "hello there", "final_route": "GENERAL"}])
    assert label.main(["import-traces", str(log)]) == 0
    assert label.main(["import-traces", str(log)]) == 0
    files = sorted(p.name for p in (dirs / "labelling").iterdir())
    assert len(files) == 2 and all("-traces" in f for f in files)          # second run didn't overwrite
    entries = yaml.safe_load((dirs / "labelling" / files[0]).read_text())
    assert entries[0]["reviewed"] is False and entries[0]["id"].startswith("observed-")


def test_import_traces_missing_log(dirs):
    assert label.main(["import-traces", str(dirs / "nope.ndjson")]) == 1


def test_accept_normalises_history_and_marks_source(dirs):
    pending = dirs / "pending.yaml"
    pending.write_text(yaml.safe_dump([
        {"id": "observed-1", "query": "and if I pushed?", "route": "CODING", "reviewed": True,
         "predicted": "GENERAL", "confidence": 0.93, "history": ["how do I rebase?"]},
        {"id": "observed-2", "query": "skip me", "route": "GENERAL", "reviewed": False},
    ]))
    assert label.main(["accept", str(pending)]) == 0
    out = yaml.safe_load((dirs / "observed.yaml").read_text())
    assert len(out) == 1
    e = out[0]
    assert is_real(e) and e["notes"].startswith("router predicted GENERAL")
    assert e["history"] == [{"role": "user", "content": "how do I rebase?"}]
    body = entry_body(e)                                                    # eval/trainer can consume it
    assert [m["role"] for m in body["messages"]] == ["user", "user"]


@pytest.mark.parametrize("bad", [{"route": "BANANA"}, {"query": "  "}])
def test_accept_rejects_invalid(dirs, bad):
    entry = {"id": "observed-x", "query": "q", "route": "MATH", "reviewed": True, **bad}
    pending = dirs / "pending.yaml"
    pending.write_text(yaml.safe_dump([entry]))
    assert label.main(["accept", str(pending)]) == 1
    assert not (dirs / "observed.yaml").exists()
