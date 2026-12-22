"""Turn real chats into labelled eval entries.

1. Get real queries, either way:
   a. Open WebUI → Settings → Chats → Export All Chats  (chat-export-*.json), then
        uv run python -m devtools.label import chat-export.json
   b. Chats you sent through a local Krishna with the dashboard on (dev profiles):
        uv run python -m devtools.label import-traces [logs/traces.ndjson]
   → tests/eval/labelling/pending-<date>-<export|traces>.yaml, each user turn pre-labelled with the
     current router's guess (`route:`) and `reviewed: false`.
   (The dashboard's "Was the route right?" buttons write pending-dashboard.yaml directly,
   already reviewed.)
2. Edit the file: fix wrong `route:` values, set `reviewed: true` on every entry you checked,
   delete entries you don't want in the corpus (private, junk).
3. uv run python -m devtools.label accept tests/eval/labelling/pending-<file>.yaml
      → appends reviewed entries to tests/eval/corpus/observed.yaml (source: observed)
4. Retrain: uv run python -m devtools.train_router

tests/eval/labelling/ is gitignored — it holds raw chat text. Only what you accept into the
corpus gets committed, so review for anything private before accepting.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from datetime import date
from pathlib import Path

import yaml

from devtools.eval_data import CORPUS_DIR, REPO_ROOT, load_corpus, normalize

LABEL_DIR = REPO_ROOT / "tests" / "eval" / "labelling"
OBSERVED = CORPUS_DIR / "observed.yaml"
ROUTES = ("CODING", "CREATIVE", "GENERAL", "MATH", "REASONING", "SEARCH", "WEATHER")
HISTORY_TURNS = 2
_SKIP_PREFIXES = ("<<KRISHNA:TITLE>>", "### Task:")   # title/tag generation prompts, not users


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):   # multimodal parts
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def _messages(chat: dict) -> list[dict]:
    """Linear message list for one exported chat (handles both export shapes)."""
    inner = chat.get("chat", chat)
    hist = (inner.get("history") or {}).get("messages")
    if isinstance(hist, dict) and hist:
        # follow the active branch back from currentId
        cur, path = inner["history"].get("currentId"), []
        while cur and cur in hist:
            path.append(hist[cur])
            cur = hist[cur].get("parentId")
        msgs = list(reversed(path)) or sorted(hist.values(), key=lambda m: m.get("timestamp", 0))
    else:
        msgs = inner.get("messages") or []
    return [{"role": m.get("role"), "content": _text(m.get("content")).strip()}
            for m in msgs if m.get("role") in ("user", "assistant")]


def _rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _history(h) -> list[dict]:
    """[{role, content}] — older dashboard traces stored the previous user turns as strings."""
    return [x if isinstance(x, dict) else {"role": "user", "content": str(x)} for x in (h or [])]


def extract_trace_turns(path: Path) -> list[dict]:
    """User turns from Krishna's NDJSON trace log (last record per id, full query only)."""
    seen = {normalize(e["query"]) for e in load_corpus()}
    by_id: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("id"):
            by_id[d["id"]] = d
    turns = []
    for d in by_id.values():
        q = (d.get("query") or "").strip()
        if not q or q.startswith(_SKIP_PREFIXES) or d.get("final_route") in ("TITLE", "OVERRIDE"):
            continue
        key = normalize(q)
        if not key or key in seen:
            continue
        seen.add(key)
        turns.append({"query": q, "history": _history(d.get("history"))})
    return turns


def extract_turns(export: list[dict]) -> list[dict]:
    seen = {normalize(e["query"]) for e in load_corpus()}
    turns = []
    for chat in export:
        msgs = _messages(chat)
        for i, m in enumerate(msgs):
            q = m["content"]
            if m["role"] != "user" or not q or q.startswith(_SKIP_PREFIXES):
                continue
            key = normalize(q)
            if key in seen:
                continue
            seen.add(key)
            prior = [h for h in msgs[:i] if h["content"] and not h["content"].startswith(_SKIP_PREFIXES)]
            history = prior[-HISTORY_TURNS:]
            turns.append({"query": q, "history": [{"role": h["role"], "content": h["content"][:500]} for h in history]})
    return turns


async def _predict(turns: list[dict]) -> None:
    os.environ.setdefault("SEMANTIC_V2_ENABLED", "true")
    os.environ.setdefault("LEARNED_ROUTER_ENABLED", "true")
    from config.settings import settings
    from router import embeddings, learned
    from router.router import _ensure_prototypes, classify
    from router.trace import init_buffer

    init_buffer(10)
    embeddings.init(settings.EMBEDDING_MODEL)
    embeddings.build_prototype_centroids(_ensure_prototypes())
    learned.load(settings.LEARNED_ROUTER_PATH)
    for t in turns:
        plan = await classify({"messages": [*t["history"], {"role": "user", "content": t["query"]}]})
        t["predicted"], t["confidence"] = plan.route, round(plan.confidence, 3)


def cmd_import(path: Path) -> int:
    export = json.loads(path.read_text())
    if isinstance(export, dict):
        export = [export]
    return _write_pending(extract_turns(export), path.name, "export")


def cmd_import_traces(path: Path) -> int:
    if not path.exists():
        print(f"no trace log at {path} — run Krishna with a dev profile (TRACE_LOG_PATH) and chat first")
        return 1
    return _write_pending(extract_trace_turns(path), path.name, "traces")


def _pending_path(kind: str) -> Path:
    """A new file each run — never overwrite one you may be halfway through reviewing."""
    out = LABEL_DIR / f"pending-{date.today()}-{kind}.yaml"
    n = 2
    while out.exists():
        out = LABEL_DIR / f"pending-{date.today()}-{kind}-{n}.yaml"
        n += 1
    return out


def _write_pending(turns: list[dict], source_name: str, kind: str) -> int:
    if not turns:
        print("no new user messages found (all empty, system prompts, or already in the corpus)")
        return 0
    asyncio.run(_predict(turns))
    turns.sort(key=lambda t: t["confidence"])          # least confident first — review those hardest
    entries = []
    for t in turns:
        eid = "observed-" + hashlib.sha1(t["query"].encode()).hexdigest()[:10]
        e = {"id": eid, "query": t["query"], "route": t["predicted"], "reviewed": False,
             "predicted": t["predicted"], "confidence": t["confidence"]}
        if t["history"]:
            e["history"] = t["history"]
        entries.append(e)
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    out = _pending_path(kind)
    header = (f"# {len(entries)} user turns from {source_name}, least-confident first.\n"
              f"# Fix `route` where wrong (one of {', '.join(ROUTES)}), set `reviewed: true`,\n"
              "# delete anything private. Then: uv run python -m devtools.label accept <this file>\n")
    out.write_text(header + yaml.safe_dump(entries, sort_keys=False, allow_unicode=True, width=120))
    print(f"→ {_rel(out)}  ({len(entries)} entries)")
    return 0


def cmd_accept(path: Path) -> int:
    entries = yaml.safe_load(path.read_text()) or []
    existing = {e["id"] for e in load_corpus()}
    accepted, bad = [], []
    for e in entries:
        if not e.get("reviewed") or e["id"] in existing:
            continue
        if e.get("route") not in ROUTES or not str(e.get("query") or "").strip():
            bad.append(e["id"])
            continue
        out = {"id": e["id"], "query": e["query"], "route": e["route"], "source": "observed"}
        if e.get("history"):
            out["history"] = _history(e["history"])
        if e.get("predicted") and e["predicted"] != e["route"]:
            out["notes"] = f"router predicted {e['predicted']} ({e.get('confidence')})"
        accepted.append(out)
    if bad:
        print(f"✗ invalid route or empty query on: {bad} — fix and re-run")
        return 1
    if not accepted:
        print("nothing to accept (mark entries `reviewed: true`)")
        return 0
    prefix = "" if OBSERVED.exists() else "# Real queries labelled via devtools.label (source: observed)\n"
    with OBSERVED.open("a") as fh:
        fh.write(prefix + yaml.safe_dump(accepted, sort_keys=False, allow_unicode=True, width=120))
    wrong = sum(1 for a in accepted if "notes" in a)
    print(f"→ appended {len(accepted)} entries to {_rel(OBSERVED)} "
          f"(router was wrong on {wrong}: {wrong / len(accepted):.0%})")
    print("next: uv run python -m devtools.train_router")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("import").add_argument("export", type=Path)
    sub.add_parser("import-traces").add_argument("log", type=Path, nargs="?", default=REPO_ROOT / "logs" / "traces.ndjson")
    sub.add_parser("accept").add_argument("pending", type=Path)
    args = ap.parse_args(argv)
    if args.cmd == "import":
        return cmd_import(args.export)
    if args.cmd == "import-traces":
        return cmd_import_traces(args.log)
    return cmd_accept(args.pending)


if __name__ == "__main__":
    sys.exit(main())
