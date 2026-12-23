"""Public chat prompts → router training data (task × live), labelled by a strong model.

Why: every other training/eval item was written by one author, so a model can learn that
author's phrasing. Real prompts from many people (WildChat, OpenAssistant) break that.

    uv sync --group train
    uv run python -m devtools.public_data build    # download + filter + sample → pool.jsonl (gitignored)
    uv run python -m devtools.public_data batches  # pool → unlabelled batches for the labeller
    uv run python -m devtools.public_data merge    # batches/labels-*.jsonl → labels.jsonl (validated)
    uv run python -m devtools.public_data audit    # agreement: batches/audit-labels.jsonl vs labels.jsonl
    uv run python -m devtools.public_data stats    # labels so far: task × live grid

Files (data/router/public/):
    pool.jsonl     sampled prompts with ids (third-party text: gitignored, rebuilt by `build`)
    labels.jsonl   {id, task, live} — committed. Text is joined back from the pool at load.
Sources (both ODC-BY / Apache-2.0, ungated on Hugging Face):
    allenai/WildChat-1M       real ChatGPT user conversations, PII-redacted by the authors
    OpenAssistant/oasst2      volunteer-written prompts
Train-only, like data/router/: anything near-duplicating eval material is dropped at load.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

from devtools.eval_data import REPO_ROOT, normalize

PUBLIC_DIR = REPO_ROOT / "data" / "router" / "public"
POOL = PUBLIC_DIR / "pool.jsonl"
LABELS = PUBLIC_DIR / "labels.jsonl"
BATCH_DIR = PUBLIC_DIR / "batches"
CACHE = Path.home() / ".cache" / "krishna" / "public"
HF = "https://huggingface.co/datasets"
WILDCHAT_SHARDS = ("train-00000-of-00014.parquet", "train-00007-of-00014.parquet")
OASST = "2023-11-05_oasst2_prompts.messages.jsonl.gz"
MAX_CHARS = 1500             # longer = pasted documents; the router truncates to 128 tokens anyway
PER_TEMPLATE = 3             # cap per 50-char normalised prefix (AutoGPT, jailbreaks, "write a concise summary…")
TASKS = ("GENERAL", "CODING", "MATH", "CREATIVE", "REASONING")
LIVE = ("none", "web", "weather")


def _fetch(url: str, dest: Path) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {url}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    return dest


def _pid(source: str, query: str, history: list[dict]) -> str:
    key = source + "|" + normalize(query) + "|" + "|".join(normalize(m["content"])[:200] for m in history)
    return "pub-" + hashlib.sha1(key.encode()).hexdigest()[:12]


def _ok(text: str) -> bool:
    t = (text or "").strip()
    return 2 <= len(t) <= MAX_CHARS


def wildchat(cache: Path, multi_share: float, rng: random.Random) -> list[dict]:
    import pyarrow.parquet as pq
    out = []
    for shard in WILDCHAT_SHARDS:
        path = _fetch(f"{HF}/allenai/WildChat-1M/resolve/main/data/{shard}", cache / f"wildchat-{shard}")
        rows = pq.read_table(path, columns=["conversation", "language", "toxic"]).to_pylist()
        for r in rows:
            conv = r["conversation"] or []
            if r["language"] != "English" or r["toxic"] or not conv or conv[0]["role"] != "user":
                continue
            # first turn; for multi-turn conversations sometimes the second user turn, with history
            if len(conv) >= 3 and rng.random() < multi_share:
                hist = [{"role": m["role"], "content": (m["content"] or "")[:600]} for m in conv[:2]]
                q = conv[2]["content"] if conv[2]["role"] == "user" else ""
                if _ok(q) and hist[1]["role"] == "assistant" and hist[0]["content"] and hist[1]["content"]:
                    out.append({"source": "wildchat", "query": q.strip(), "history": hist})
                    continue
            if _ok(conv[0]["content"]):
                out.append({"source": "wildchat", "query": conv[0]["content"].strip(), "history": []})
    return out


def oasst(cache: Path) -> list[dict]:
    path = _fetch(f"{HF}/OpenAssistant/oasst2/resolve/main/{OASST}", cache / OASST)
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            if m.get("lang") == "en" and m.get("role") == "prompter" and not m.get("parent_id") and _ok(m.get("text")):
                out.append({"source": "oasst2", "query": m["text"].strip(), "history": []})
    return out


def build(n: int, n_oasst: int, multi_share: float, seed: int, cache: Path) -> list[dict]:
    rng = random.Random(seed)
    wc, oa = wildchat(cache, multi_share, rng), oasst(cache)
    print(f"  candidates: wildchat {len(wc)}, oasst2 {len(oa)}")
    pool, seen, per_tpl = [], set(), Counter()
    for src, items, quota in (("wildchat", wc, n - n_oasst), ("oasst2", oa, n_oasst)):
        rng.shuffle(items)
        taken = 0
        for it in items:
            norm = normalize(it["query"])
            tpl = re.sub(r"\W+", " ", it["query"].lower())[:50]
            if norm in seen or per_tpl[tpl] >= PER_TEMPLATE:
                continue
            seen.add(norm)
            per_tpl[tpl] += 1
            it["id"] = _pid(src, it["query"], it["history"])
            pool.append(it)
            taken += 1
            if taken >= quota:
                break
    return pool


# ── labels ───────────────────────────────────────────────────────────────────
def load_pool() -> dict[str, dict]:
    if not POOL.exists():
        return {}
    return {e["id"]: e for e in map(json.loads, POOL.read_text(encoding="utf-8").splitlines()) if e}


def load_labels() -> dict[str, dict]:
    if not LABELS.exists():
        return {}
    out = {}
    for i, line in enumerate(LABELS.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        lab = json.loads(line)
        if lab.get("skip"):                       # non-English / empty / unusable: kept so it isn't re-queued
            out[lab["id"]] = lab
            continue
        if lab.get("task") not in TASKS or lab.get("live") not in LIVE:
            raise ValueError(f"labels.jsonl line {i + 1}: bad label {lab}")
        out[lab["id"]] = lab
    return out


def load_public(guard: bool = True) -> list[dict]:
    """Labelled public prompts in data/router's entry format (task, live None|web|weather)."""
    from devtools.train_data import legacy_route
    pool, labels = load_pool(), load_labels()
    entries = []
    for pid, lab in labels.items():
        e = pool.get(pid)
        if e is None or lab.get("skip"):
            continue
        live = None if lab["live"] == "none" else lab["live"]
        entries.append({"id": pid, "query": e["query"], "history": e["history"], "task": lab["task"],
                        "live": live, "route": legacy_route(lab["task"], live), "file": e["source"],
                        "source": "public"})
    if guard and entries:
        from devtools.train_data import leaks
        bad = leaks(entries)
        entries = [e for e in entries if e["id"] not in bad]
    return entries


def write_batches(size: int) -> int:
    """Unlabelled pool items → batches/batch-NNN.jsonl (id, query, short context) for the labeller."""
    from router.finetuned import context_text
    pool, labels = load_pool(), load_labels()
    todo = [e for e in pool.values() if e["id"] not in labels]
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    for old in BATCH_DIR.glob("batch-*.jsonl"):
        old.unlink()
    for b in range(0, len(todo), size):
        with open(BATCH_DIR / f"batch-{b // size:03d}.jsonl", "w", encoding="utf-8") as f:
            for e in todo[b:b + size]:
                f.write(json.dumps({"id": e["id"], "q": e["query"][:700],
                                    "ctx": context_text(e["history"])[:400]}, ensure_ascii=False) + "\n")
    return len(todo)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def merge() -> tuple[int, list[str]]:
    """Append validated labeller output to labels.jsonl. A labels file must match its batch
    line-for-line (same ids, same order) or it's rejected whole."""
    labels, problems, added = load_labels(), [], 0
    for lf in sorted(BATCH_DIR.glob("labels-*.jsonl")):
        batch = BATCH_DIR / lf.name.replace("labels-", "batch-")
        if not batch.exists():
            problems.append(f"{lf.name}: no matching batch")
            continue
        want = [r["id"] for r in _read_jsonl(batch)]
        try:
            got = _read_jsonl(lf)
        except json.JSONDecodeError as e:
            problems.append(f"{lf.name}: bad JSON ({e})")
            continue
        bad = [g for g in got if not g.get("skip") and (g.get("task") not in TASKS or g.get("live") not in LIVE)]
        if [g.get("id") for g in got] != want or bad:
            problems.append(f"{lf.name}: {len(got)} lines vs {len(want)} in batch, {len(bad)} invalid labels")
            continue
        for g in got:
            if g["id"] not in labels:
                labels[g["id"]] = ({"id": g["id"], "skip": True, "why": g.get("why", "")} if g.get("skip")
                                   else {"id": g["id"], "task": g["task"], "live": g["live"]})
                added += 1
    with open(LABELS, "w", encoding="utf-8") as f:
        for lab in labels.values():
            f.write(json.dumps(lab, ensure_ascii=False) + "\n")
    return added, problems


def _kappa(a: list[str], b: list[str]) -> float:
    cats = sorted(set(a) | set(b))
    po = sum(x == y for x, y in zip(a, b)) / len(a)
    pe = sum((a.count(c) / len(a)) * (b.count(c) / len(b)) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def audit() -> dict:
    labels = load_labels()
    second = {g["id"]: g for g in _read_jsonl(BATCH_DIR / "audit-labels.jsonl")}
    pairs = [(labels[i], g) for i, g in second.items()
             if i in labels and not labels[i].get("skip") and not g.get("skip")]
    pool = load_pool()
    out = {"n": len(pairs)}
    for key in ("task", "live"):
        a, b = [p[0][key] for p in pairs], [p[1][key] for p in pairs]
        out[key] = {"agreement": round(sum(x == y for x, y in zip(a, b)) / len(a), 3), "kappa": round(_kappa(a, b), 3)}
    out["disagreements"] = [
        {"id": x["id"], "q": pool.get(x["id"], {}).get("query", "")[:90], "first": f"{x['task']}+{x['live']}",
         "second": f"{y['task']}+{y['live']}"} for x, y in pairs if (x["task"], x["live"]) != (y["task"], y["live"])]
    out["confusions"] = Counter(f"{x['task']}→{y['task']}" for x, y in pairs if x["task"] != y["task"]).most_common(8)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--n", type=int, default=6000)
    b.add_argument("--oasst", type=int, default=1000)
    b.add_argument("--multi-share", type=float, default=0.25)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--cache", type=Path, default=CACHE)
    bt = sub.add_parser("batches")
    bt.add_argument("--size", type=int, default=100)
    sub.add_parser("stats")
    sub.add_parser("merge")
    sub.add_parser("audit")
    args = ap.parse_args(argv)

    if args.cmd == "build":
        pool = build(args.n, args.oasst, args.multi_share, args.seed, args.cache)
        PUBLIC_DIR.mkdir(parents=True, exist_ok=True)
        with open(POOL, "w", encoding="utf-8") as f:
            for e in pool:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"pool: {len(pool)} ({Counter(e['source'] for e in pool)}, multi-turn {sum(bool(e['history']) for e in pool)}) → {POOL}")
    elif args.cmd == "merge":
        added, problems = merge()
        print(f"merged {added} new labels → {LABELS}")
        for p in problems:
            print(f"  ✗ {p}")
        return 1 if problems else 0
    elif args.cmd == "audit":
        a = audit()
        print(f"audit n={a['n']}  task agreement {a['task']['agreement']:.1%} (κ {a['task']['kappa']})  "
              f"live agreement {a['live']['agreement']:.1%} (κ {a['live']['kappa']})")
        print("  task confusions (first→second):", a["confusions"])
        for d in a["disagreements"]:
            print(f"  {d['first']:<18} {d['second']:<18} {d['q']!r}")
    elif args.cmd == "batches":
        print(f"{write_batches(args.size)} unlabelled → {BATCH_DIR}")
    else:
        labels, pool = load_labels(), load_pool()
        grid = Counter((l["task"], l["live"]) for l in labels.values() if not l.get("skip"))
        print(f"labelled {len(labels)} / pool {len(pool)}  (skipped {sum(bool(l.get('skip')) for l in labels.values())})")
        print(f"  {'task':<10} {'none':>6} {'web':>6} {'weather':>8}")
        for t in TASKS:
            print(f"  {t:<10} " + " ".join(f"{grid[(t, l)]:>6}" for l in LIVE))
        kept = load_public(guard=True)
        print(f"  after leakage guard: {len(kept)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
