"""Generated router training data (data/router/): load, validate, guard against leakage.

    uv run python -m devtools.train_data            # counts by task × live, leakage report
    uv run python -m devtools.train_data --no-embed # exact-duplicate checks only (fast)

Train-only data. Anything that duplicates or near-duplicates (cosine ≥ LEAK_COSINE) an
evaluation item — corpus dev/test, slice probes, real (observed) entries in any split — is
dropped by `load_generated(guard=True)`, so it can never inflate a score.
See data/router/README.md for the labelling guide.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

import yaml

from devtools.eval_data import (REPO_ROOT, assign_splits, find_leaks, is_real, load_corpus, load_prototypes,
                                normalize)

DATA_DIR = REPO_ROOT / "data" / "router"
PROBES_DIR = REPO_ROOT / "tests" / "eval" / "probes"
TOPIC_DIR = REPO_ROOT / "tests" / "eval" / "topic_change"
TASKS = ("GENERAL", "CODING", "MATH", "CREATIVE", "REASONING")
LIVE = (None, "web", "weather")
LEAK_COSINE = 0.92          # vs corpus dev/test and real entries
PROBE_COSINE = 0.80         # vs slice probes: stricter, they're the independent check and my
                            # own phrasing drifts toward them (same template, different numbers)


def legacy_route(task: str, live: str | None) -> str:
    """7-route label for the old classifier / eval corpus (GENERAL + web = SEARCH, …)."""
    if task == "GENERAL" and live:
        return {"web": "SEARCH", "weather": "WEATHER"}[live]
    return task


def _history(h) -> list[dict]:
    out = []
    for i, m in enumerate(h or []):
        if isinstance(m, dict):
            out.append({"role": m["role"], "content": m["content"]})
        else:
            out.append({"role": "user" if i % 2 == 0 else "assistant", "content": str(m)})
    return out


def parse_file(path: Path) -> list[dict]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    default = raw.get("task")
    out = []
    for i, item in enumerate(raw.get("items") or []):
        if isinstance(item, str):
            item = {"q": item}
        task = item.get("t", default)
        live = item.get("l")
        q = str(item.get("q") or "").strip()
        hist = _history(item.get("h"))
        where = f"{path.name} item {i + 1}"
        if task not in TASKS:
            raise ValueError(f"{where}: task {task!r} not in {TASKS}")
        if live not in LIVE:
            raise ValueError(f"{where}: live {live!r} not in {LIVE}")
        if not q:
            raise ValueError(f"{where}: empty query")
        if hist and hist[-1]["role"] != "assistant":
            raise ValueError(f"{where}: history must end with an assistant turn")
        key = normalize(q) + "|" + "|".join(normalize(m["content"]) for m in hist)
        out.append({
            "id": "gen-" + hashlib.sha1(key.encode()).hexdigest()[:10],
            "query": q, "task": task, "live": live, "route": legacy_route(task, live),
            "history": hist, "file": path.name, "source": "generated",
        })
    return out


def load_raw() -> list[dict]:
    entries: list[dict] = []
    for f in sorted(DATA_DIR.glob("*.yaml")):
        entries.extend(parse_file(f))
    return entries


def _load_items(folder: Path) -> list[dict]:
    out: list[dict] = []
    for f in sorted(folder.glob("*.yaml")):
        out.extend(yaml.safe_load(f.read_text(encoding="utf-8")) or [])
    return out


def load_probes() -> list[dict]:
    return _load_items(PROBES_DIR)


def load_topic_change() -> list[dict]:
    """Topic switches and follow-ups after a real-looking exchange. Kept apart from the probes so
    probe scores stay comparable across runs; report-only, like them."""
    return _load_items(TOPIC_DIR)


def eval_items() -> list[dict]:
    """Everything a generated example must not resemble."""
    corpus = load_corpus()
    splits = assign_splits(corpus, find_leaks(corpus, load_prototypes()))   # same call as the eval and trainer
    held = [e for e in corpus if splits[e["id"]] in ("dev", "test") or is_real(e)]
    return held + load_probes() + load_topic_change()


def _convo_text(e: dict) -> str:
    """What a multi-turn item 'is': the user turns plus the final query (assistant text varies)."""
    users = [m["content"] for m in e.get("history") or [] if m.get("role") == "user"]
    return " | ".join([*users, e["query"]])


def leaks(generated: list[dict], use_embeddings: bool = True) -> dict[str, str]:
    """generated id → reason, for examples too close to an eval item (or an earlier generated one)."""
    out: dict[str, str] = {}
    evals = eval_items()
    eval_norm = {normalize(e["query"]): e["id"] for e in evals}
    seen: dict[str, str] = {}
    for g in generated:
        n = normalize(g["query"])
        if n in eval_norm and not g["history"]:
            out[g["id"]] = f"exact: {eval_norm[n]}"
        elif g["id"] in seen:
            out[g["id"]] = f"duplicate of {seen[g['id']]}"
        seen.setdefault(g["id"], g["file"])
    if use_embeddings:
        from router import embeddings
        if embeddings.is_available() or embeddings.init():
            import numpy as np
            def unit(texts):
                # near-dup detection needs the gist, not 1,500-char public prompts (memory)
                texts = [t[:400] for t in texts]
                v = np.vstack([embeddings.encode_batch(texts[i:i + 64]) for i in range(0, len(texts), 64)])
                return v / np.linalg.norm(v, axis=1, keepdims=True)

            rest = [g for g in generated if g["id"] not in out]
            # single-turn: compare queries. Multi-turn: compare whole conversations (user turns +
            # query) against multi-turn eval items — a short follow-up alone ("and tomorrow?") is
            # generic, but the same follow-up to the same question is a copy.
            for multi in (False, True):
                gs = [g for g in rest if bool(g["history"]) == multi]
                es = [e for e in evals if bool(e.get("history")) == multi]
                if not gs or not es:
                    continue
                text = _convo_text if multi else (lambda e: e["query"])
                sims = unit([text(g) for g in gs]) @ unit([text(e) for e in es]).T
                limit = np.array([PROBE_COSINE if str(e["id"]).startswith("probe-") else LEAK_COSINE for e in es])
                over = sims >= limit                       # per eval item: probes get the stricter bar
                for gi, g in enumerate(gs):
                    if over[gi].any():
                        j = int(np.argmax(np.where(over[gi], sims[gi], -1)))
                        out[g["id"]] = f"near-dup {sims[gi, j]:.3f}: {es[j]['id']}"
            # A topic switch is a self-contained question, so its text alone must not be in training
            # either, whatever history the training copy has (the loop above never compares those).
            sw = [e for e in evals if "switch" in str(e["id"]) and e.get("history")]
            gs = [g for g in rest if g["id"] not in out]
            if sw and gs:
                texts = sorted({g["query"] for g in gs})
                sims = unit(texts) @ unit([e["query"] for e in sw]).T
                hit = {t: (float(r.max()), sw[int(r.argmax())]["id"]) for t, r in zip(texts, sims) if r.max() >= LEAK_COSINE}
                for g in gs:
                    if g["query"] in hit:
                        out[g["id"]] = "near-dup {:.3f}: {} (question alone)".format(*hit[g["query"]])
    return out


def load_generated(guard: bool = True, use_embeddings: bool = True) -> list[dict]:
    entries = load_raw()
    if not guard:
        return entries
    bad = leaks(entries, use_embeddings)
    return [e for e in entries if e["id"] not in bad]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-embed", action="store_true")
    args = ap.parse_args(argv)
    entries = load_raw()
    bad = leaks(entries, use_embeddings=not args.no_embed)
    kept = [e for e in entries if e["id"] not in bad]
    print(f"generated={len(entries)}  kept={len(kept)}  dropped={len(bad)}")
    grid = Counter((e["task"], e["live"] or "-") for e in kept)
    print(f"  {'task':<10} {'none':>6} {'web':>6} {'weather':>8} {'total':>6}")
    for t in TASKS:
        row = [grid[(t, l)] for l in ("-", "web", "weather")]
        print(f"  {t:<10} {row[0]:>6} {row[1]:>6} {row[2]:>8} {sum(row):>6}")
    print(f"  multi-turn: {sum(bool(e['history']) for e in kept)}")
    for f, n in sorted(Counter(e["file"] for e in kept).items()):
        print(f"  {f:<28} {n}")
    for gid, why in list(bad.items())[:25]:
        q = next(e["query"] for e in entries if e["id"] == gid)
        print(f"  drop {gid} {why:<40} {q[:60]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
