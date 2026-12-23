"""Dev dashboard: trace log, endpoints, label file, auth."""
from __future__ import annotations

import json
from dataclasses import replace

import pytest
import yaml
from fastapi.testclient import TestClient

from dashboard import api as dash
from router import trace as trace_mod
from router.trace import RouteTrace, TraceBuffer


@pytest.fixture
def env(tmp_path, monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings, "DASHBOARD_ENABLED", True)
    monkeypatch.setattr(settings, "TRACE_LOG_PATH", str(tmp_path / "traces.ndjson"))
    monkeypatch.setattr(settings, "LABEL_DIR", str(tmp_path / "labelling"))
    buf = TraceBuffer(maxsize=50)
    monkeypatch.setattr(trace_mod, "_buffer", buf)
    return settings, buf, tmp_path


def app():
    from fastapi import FastAPI
    a = FastAPI()
    a.include_router(dash.router)
    return a


def add(buf, route="MATH", query="who won the final and what was the score?", **kw):
    return buf.add(RouteTrace(query_preview=query[:80], final_route=route, confidence_band="MEDIUM",
                              confidence_score=0.5, model="qwen3:1.7b", method="learned", query=query, **kw))


def test_buffer_adds_id_ts_and_logs_twice(env):
    settings, buf, tmp = env
    d = add(buf)
    assert len(d["id"]) == 12 and d["ts"] > 0
    d["execution"] = {"latency_ms": 1234.0}
    trace_mod.trace_done(d)
    lines = (tmp / "traces.ndjson").read_text().splitlines()
    assert len(lines) == 2
    merged = dash.read_log(settings.TRACE_LOG_PATH, 10)
    assert len(merged) == 1 and merged[0]["execution"]["latency_ms"] == 1234.0     # last write wins


def test_read_log_newest_first_and_skips_garbage(env):
    settings, buf, tmp = env
    a = add(buf, query="first")
    b = add(buf, query="second")
    with open(settings.TRACE_LOG_PATH, "a") as fh:
        fh.write("not json\n")
    out = dash.read_log(settings.TRACE_LOG_PATH, 10)
    assert [t["query"] for t in out] == ["second", "first"]
    assert dash.read_log(settings.TRACE_LOG_PATH, 1)[0]["id"] == b["id"]
    assert a["id"] != b["id"]


def test_no_log_when_path_empty(env, monkeypatch):
    settings, buf, tmp = env
    monkeypatch.setattr(settings, "TRACE_LOG_PATH", "")
    add(buf)
    assert not (tmp / "traces.ndjson").exists()


def test_disabled_dashboard_is_404(env, monkeypatch):
    settings, _, _ = env
    monkeypatch.setattr(settings, "DASHBOARD_ENABLED", False)
    c = TestClient(app())
    assert c.get("/api/krishna/dashboard").status_code == 404
    assert c.get("/api/krishna/dashboard/traces").status_code == 404


def test_page_and_traces_endpoint(env):
    _, buf, _ = env
    add(buf)
    c = TestClient(app())
    r = c.get("/api/krishna/dashboard")
    assert r.status_code == 200 and "Krishna Dev Dashboard" in r.text
    data = c.get("/api/krishna/dashboard/traces?limit=5").json()
    assert data["source"] == "log" and data["count"] == 1 and data["traces"][0]["final_route"] == "MATH"


def test_label_writes_accept_compatible_entry(env):
    _, buf, tmp = env
    d = add(buf, history=["earlier question"])          # old string form → normalised
    c = TestClient(app())
    r = c.post("/api/krishna/dashboard/label", json={"id": d["id"], "route": "search"})
    assert r.status_code == 200
    entries = yaml.safe_load((tmp / "labelling" / "pending-dashboard.yaml").read_text())
    e = entries[0]
    assert e["route"] == "SEARCH" and e["predicted"] == "MATH" and e["reviewed"] is True
    assert e["id"].startswith("observed-") and e["history"] == [{"role": "user", "content": "earlier question"}]
    # relabel the same query → replaced, not duplicated
    c.post("/api/krishna/dashboard/label", json={"id": d["id"], "route": "REASONING"})
    entries = yaml.safe_load((tmp / "labelling" / "pending-dashboard.yaml").read_text())
    assert len(entries) == 1 and entries[0]["route"] == "REASONING"


def test_label_ids_match_devtools_scheme(env):
    """devtools.label import and the dashboard must produce the same id for the same query."""
    import hashlib
    _, buf, tmp = env
    q = "and what if I already pushed it?"
    d = add(buf, query=q)
    TestClient(app()).post("/api/krishna/dashboard/label", json={"id": d["id"], "route": "CODING"})
    e = yaml.safe_load((tmp / "labelling" / "pending-dashboard.yaml").read_text())[0]
    assert e["id"] == "observed-" + hashlib.sha1(q.encode()).hexdigest()[:10]


@pytest.mark.parametrize("payload,code", [
    ({"id": "nope", "route": "MATH"}, 404),
    ({"id": "x", "route": "BANANA"}, 400),
])
def test_label_errors(env, payload, code):
    assert TestClient(app()).post("/api/krishna/dashboard/label", json=payload).status_code == code


def test_label_refuses_trace_without_full_query(env):
    _, buf, _ = env
    d = buf.add(RouteTrace(query_preview="short", final_route="GENERAL"))
    r = TestClient(app()).post("/api/krishna/dashboard/label", json={"id": d["id"], "route": "MATH"})
    assert r.status_code == 409


def test_data_endpoints_are_admin_protected():
    from middleware.auth import _ADMIN_PATHS
    for p in ("/api/krishna/dashboard/traces", "/api/krishna/dashboard/status", "/api/krishna/dashboard/label"):
        assert p in _ADMIN_PATHS
    assert "/api/krishna/dashboard" not in _ADMIN_PATHS      # static page only, no data


def test_full_query_only_kept_when_enabled(monkeypatch):
    import asyncio
    from config.settings import settings
    from router import router as router_mod

    body = {"messages": [{"role": "user", "content": "first"}, {"role": "assistant", "content": "ok"},
                         {"role": "user", "content": "hello there friend"}]}
    assert router_mod._previous_turns(body) == [{"role": "user", "content": "first"},
                                                {"role": "assistant", "content": "ok"}]
    monkeypatch.setattr(settings, "DASHBOARD_ENABLED", False)
    plan = asyncio.run(router_mod.classify(body))
    assert plan._trace_dict is None or plan._trace_dict.get("query") is None


def test_label_predicted_uses_7way_for_live_need(env):
    _, buf, tmp = env
    d = add(buf, route="GENERAL", query="who won the final?", live="web")
    TestClient(app()).post("/api/krishna/dashboard/label", json={"id": d["id"], "route": "SEARCH"})
    e = yaml.safe_load((tmp / "labelling" / "pending-dashboard.yaml").read_text())[0]
    assert e["predicted"] == "SEARCH" and e["route"] == "SEARCH"


# ── architecture page ─────────────────────────────────────────────────────────

def test_architecture_page_covers_every_stage():
    """Adding a pipeline stage without describing it in dashboard/architecture.py fails here."""
    from dashboard import architecture
    from pipeline.stages import STAGES
    names = [type(s).__name__ for s in STAGES]
    assert not [n for n in names if n not in architecture.PIPELINE], "describe new stages in dashboard/architecture.py"
    assert not [n for n in architecture.PIPELINE if n not in names], "remove stages that no longer exist"


def test_architecture_names_real_flags_and_trace_fields():
    from config.settings import settings
    from dashboard import architecture
    from router.trace import RouteTrace
    named = {f for group in (architecture.PIPELINE.values(), architecture.ROUTER, architecture.SERVICES, architecture.SIDE)
             for item in group for f in item["flags"]} | set(architecture.FLAG_HELP)
    assert not [f for f in named if not hasattr(settings, f)]
    fields = set(RouteTrace.__dataclass_fields__)
    assert not [r["key"] for r in architecture.ROUTER if r["key"] not in fields | {"plan"}]
    assert not [s["setting"] for s in architecture.SERVICES if s["setting"] and not hasattr(settings, s["setting"])]


def test_architecture_endpoints(env):
    c = TestClient(app())
    page = c.get("/api/krishna/dashboard/architecture")
    assert page.status_code == 200 and "architecture.json" in page.text
    d = c.get("/api/krishna/dashboard/architecture.json").json()
    assert [p["key"] for p in d["pipeline"]][0] == "SafetyStage" and d["undocumented"] == []
    assert {r["name"] for r in d["routes"]} >= {"GENERAL", "CODING", "MATH"}
    assert any(f["name"] == "DASHBOARD_ENABLED" and f["on"] for f in d["flags"])
    assert all(p["state"] in ("on", "off", "partial") for p in d["pipeline"] + d["router"])


def test_architecture_json_is_admin_only(env, monkeypatch):
    from config.settings import settings
    from middleware.auth import AuthMiddleware
    monkeypatch.setattr(settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(settings, "AUTH_TOKEN", "user-tok")
    monkeypatch.setattr(settings, "ADMIN_TOKEN", "admin-tok")
    a = app()
    a.add_middleware(AuthMiddleware)
    c = TestClient(a)
    assert c.get("/api/krishna/dashboard/architecture.json", headers={"Authorization": "Bearer user-tok"}).status_code in (401, 403)
    assert c.get("/api/krishna/dashboard/architecture.json", headers={"Authorization": "Bearer admin-tok"}).status_code == 200


@pytest.mark.parametrize("payload,route,task,live", [
    ({"task": "GENERAL", "live": "web"}, "SEARCH", "GENERAL", "web"),        # folds to the corpus's 7-way label
    ({"task": "GENERAL", "live": "weather"}, "WEATHER", "GENERAL", "weather"),
    ({"task": "CODING", "live": "web"}, "CODING", "CODING", "web"),          # live kept alongside
    ({"task": "MATH"}, "MATH", "MATH", "none"),
    ({"route": "SEARCH"}, "SEARCH", "GENERAL", "web"),                       # legacy payload still works
])
def test_label_task_and_live(env, payload, route, task, live):
    _, buf, tmp = env
    d = add(buf, route="MATH")
    assert TestClient(app()).post("/api/krishna/dashboard/label", json={"id": d["id"], **payload}).status_code == 200
    e = yaml.safe_load((tmp / "labelling" / "pending-dashboard.yaml").read_text())[0]
    assert (e["route"], e["task"], e["live"]) == (route, task, live)
    assert e["predicted_task"] == "MATH"


def test_label_rejects_bad_task_or_live(env):
    _, buf, _ = env
    d = add(buf)
    c = TestClient(app())
    assert c.post("/api/krishna/dashboard/label", json={"id": d["id"], "task": "SEARCH"}).status_code == 400
    assert c.post("/api/krishna/dashboard/label", json={"id": d["id"], "task": "MATH", "live": "maybe"}).status_code == 400
    assert c.post("/api/krishna/dashboard/label", json={"id": d["id"]}).status_code == 400


def test_saved_label_is_returned_with_its_trace(env):
    """The page shows a label as saved from this field, including after a reload."""
    _, buf, tmp = env
    c = TestClient(app())
    d, other = add(buf, query="weather in surat"), add(buf, query="something else")
    r = c.post("/api/krishna/dashboard/label", json={"id": d["id"], "task": "GENERAL", "live": "weather"}).json()
    assert r["label"] == {"task": "GENERAL", "live": "weather"}
    body = c.get("/api/krishna/dashboard/traces").json()
    got = {t["id"]: t["label"] for t in body["traces"]}
    assert got == {d["id"]: {"task": "GENERAL", "live": "weather"}, other["id"]: None}
    assert body["labels_saved"] == 1


def test_labels_unreviewed_or_unreadable_file(env):
    _, buf, tmp = env
    d = add(buf, query="weather in surat")
    f = tmp / "labelling" / "pending-dashboard.yaml"
    f.parent.mkdir()
    f.write_text(yaml.safe_dump([{"id": dash._label_id(d["query"]), "route": "SEARCH", "reviewed": False}]))
    c = TestClient(app())
    assert c.get("/api/krishna/dashboard/traces").json()["traces"][0]["label"] is None
    f.write_text("- id: [half edited")
    r = c.get("/api/krishna/dashboard/traces")
    assert r.status_code == 200 and r.json()["traces"][0]["label"] is None
