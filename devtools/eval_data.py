"""Routing eval data: corpus + prototypes loading, stable train/dev/test split, leakage detection.

Shared by the eval harness (tests/eval/) and the router classifier trainer so both
agree on which queries are held out.

Split rules
- Assignment is by hash of the entry id: stable as the corpus grows (adding entries never
  reshuffles existing ones), no split file to maintain.
- Entries that duplicate or near-duplicate a prototype phrase are *leaked*: the router has
  effectively seen them. They're forced into `train` so they can't inflate dev/test.
- Real queries (`source: observed`, from devtools.label / the dashboard) are split by the
  same rule and also reported on their own (real-train / real-dev / real-test). Real-test is
  the main scoreboard (phase 5); like test, it is never used for any decision.

    uv run python -m devtools.eval_data            # split sizes + leakage report
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO_ROOT / "tests" / "eval" / "corpus"
PROTOTYPES_PATH = REPO_ROOT / "config" / "prototypes.yaml"

SPLITS = ("train", "dev", "test")
_SPLIT_CUTS = (60, 80)          # hash % 100: <60 train, <80 dev, else test
NEAR_DUP_COSINE = 0.95


def load_corpus() -> list[dict]:
    entries: list[dict] = []
    for f in sorted(CORPUS_DIR.glob("*.yaml")):
        with f.open() as fh:
            entries.extend(yaml.safe_load(fh) or [])
    return entries


def is_real(entry: dict) -> bool:
    """A real user query (labelled from chats), as opposed to hand-written or generated."""
    return entry.get("source") == "observed"


def load_prototypes() -> dict[str, list[str]]:
    with PROTOTYPES_PATH.open() as fh:
        return yaml.safe_load(fh) or {}


def entry_body(entry: dict) -> dict:
    """Chat request body for a corpus entry (history first, query last)."""
    messages = [{"role": m["role"], "content": m["content"]} for m in entry.get("history") or []]
    messages.append({"role": "user", "content": entry["query"]})
    return {"model": "eval", "messages": messages, "stream": False}


def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def hash_split(entry_id: str) -> str:
    bucket = int(hashlib.sha1(entry_id.encode()).hexdigest(), 16) % 100
    if bucket < _SPLIT_CUTS[0]:
        return "train"
    if bucket < _SPLIT_CUTS[1]:
        return "dev"
    return "test"


def find_leaks(corpus: list[dict], prototypes: dict[str, list[str]], use_embeddings: bool = True) -> dict[str, str]:
    """id → reason, for corpus entries that duplicate a prototype phrase."""
    proto_texts = [p for phrases in prototypes.values() for p in phrases]
    proto_norm = {normalize(p) for p in proto_texts}
    leaks: dict[str, str] = {}
    for e in corpus:
        if e["query"] and normalize(e["query"]) in proto_norm:
            leaks[e["id"]] = "exact"

    if use_embeddings:
        from router import embeddings
        if embeddings.is_available() or embeddings.init():
            import numpy as np
            rest = [e for e in corpus if e["id"] not in leaks and e["query"]]
            q = np.array(embeddings.encode_batch([e["query"] for e in rest]))
            p = np.array(embeddings.encode_batch(proto_texts))
            q /= np.linalg.norm(q, axis=1, keepdims=True)
            p /= np.linalg.norm(p, axis=1, keepdims=True)
            best = (q @ p.T).max(axis=1)
            for e, sim in zip(rest, best):
                if sim >= NEAR_DUP_COSINE:
                    leaks[e["id"]] = f"near-dup {sim:.3f}"
    return leaks


def duplicate_groups(corpus: list[dict], use_embeddings: bool = True) -> dict[str, str]:
    """id → group representative id. Exact (normalized) and near-duplicate (cosine ≥
    NEAR_DUP_COSINE) queries with the same history are grouped, so a paraphrase can't sit
    in train while its twin is in test."""
    parent = {e["id"]: e["id"] for e in corpus}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    def key(e):
        return str(e.get("history") or "")

    seen: dict[tuple, str] = {}
    for e in corpus:
        k = (normalize(e["query"]), key(e))
        if k in seen:
            union(seen[k], e["id"])
        else:
            seen[k] = e["id"]

    if use_embeddings:
        from router import embeddings
        if embeddings.is_available() or embeddings.init():
            import numpy as np
            rows = [e for e in corpus if e["query"]]
            v = np.array(embeddings.encode_batch([e["query"] for e in rows]))
            v /= np.linalg.norm(v, axis=1, keepdims=True)
            sims = v @ v.T
            for i, j in zip(*np.where(np.triu(sims, k=1) >= NEAR_DUP_COSINE)):
                if key(rows[i]) == key(rows[j]):
                    union(rows[i]["id"], rows[j]["id"])
    return {eid: find(eid) for eid in parent}


def assign_splits(corpus: list[dict], leaks: dict[str, str], groups: dict[str, str] | None = None) -> dict[str, str]:
    """Leaked entries → train; everything else by hash of its duplicate-group representative."""
    groups = groups if groups is not None else duplicate_groups(corpus)
    leaked_groups = {groups[eid] for eid in leaks}
    return {
        e["id"]: "train" if groups[e["id"]] in leaked_groups else hash_split(groups[e["id"]])
        for e in corpus
    }


def main() -> int:
    corpus, protos = load_corpus(), load_prototypes()
    leaks = find_leaks(corpus, protos)
    splits = assign_splits(corpus, leaks)
    groups = duplicate_groups(corpus)
    multi = sum(1 for eid, rep in groups.items() if eid != rep)
    print(f"duplicate-grouped entries={multi}")
    print(f"corpus={len(corpus)}  prototypes={sum(map(len, protos.values()))}  "
          f"leaked={len(leaks)} ({sum(r == 'exact' for r in leaks.values())} exact)")
    by_route: dict[str, Counter] = {}
    for e in corpus:
        by_route.setdefault(e["route"], Counter())[splits[e["id"]]] += 1
    print(f"  {'route':<10} " + " ".join(f"{s:>6}" for s in SPLITS))
    for route, c in sorted(by_route.items()):
        print(f"  {route:<10} " + " ".join(f"{c[s]:>6}" for s in SPLITS))
    total = Counter(splits.values())
    print(f"  {'TOTAL':<10} " + " ".join(f"{total[s]:>6}" for s in SPLITS))
    real = Counter(splits[e["id"]] for e in corpus if is_real(e))
    print(f"  {'REAL':<10} " + " ".join(f"{real[s]:>6}" for s in SPLITS)
          + "   (source: observed — phase 5 target: 300+)")
    for eid, why in list(leaks.items())[:10]:
        print(f"  leak: {eid:<32} {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
