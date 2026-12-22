"""Routing error analysis (phase 5.1): where does the router go wrong, and why?

    uv run python -m devtools.error_analysis                 # auto: real-dev if ≥30 real entries, else synthetic dev
    uv run python -m devtools.error_analysis --source real   # real queries only (source: observed)
    uv run python -m devtools.error_analysis --split train   # errors the model makes on its own training data
    uv run python -m devtools.error_analysis --source probes # tests/eval/probes/ — slice probes, never trained on
    uv run python -m devtools.error_analysis --json

Writes tests/eval/reports/error-analysis.md (gitignored) and prints a summary:
- confusion matrix (gold × predicted)
- slices (follow-ups, short, URL, numbers outside maths, mixed intent, non-English), each
  with accuracy and *excess errors* (errors beyond what the overall error rate predicts)
- why each misroute happened: the learned router is linear, so the margin of the wrong
  route over the right one splits exactly into per-signal contributions, each measured
  against the average training query (the trainer's scaler mean): embedding, each
  stage-score block, flags, length, plus the class prior. Lock misroutes name the lock rule.
- confidently wrong (HIGH/LOCK band) misroutes, listed first

Never runs on the test split: error analysis drives decisions, and test is report-only.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from devtools.eval_data import REPO_ROOT, assign_splits, entry_body, find_leaks, is_real, load_corpus, load_prototypes

REPORT = REPO_ROOT / "tests" / "eval" / "reports" / "error-analysis.md"
PROBES_DIR = REPO_ROOT / "tests" / "eval" / "probes"
ROUTES = ("CODING", "CREATIVE", "GENERAL", "MATH", "REASONING", "SEARCH", "WEATHER")
MIN_REAL_FOR_AUTO = 30

# ── slices ──────────────────────────────────────────────────────────────────
_FOLLOW_START = re.compile(r"^\s*(and|so|but|also|then|ok(ay)?|what about|how about|what if|why not|same)\b", re.I)
_PRONOUN = re.compile(r"\b(it|that|this|those|them|these|same|one)\b", re.I)
_URL = re.compile(r"https?://|www\.", re.I)
_DIGIT = re.compile(r"\d")
_INTENT_GROUPS = {
    "code": r"\b(code|function|script|debug|python|javascript|sql|regex|compile|bug|api)\b",
    "write": r"\b(write|poem|story|essay|haiku|lyrics|rewrite)\b",
    "compute": r"\b(calculate|compute|solve|how much|percent|percentage|sum of|convert)\b",
    "lookup": r"\b(latest|news|current|today|tonight|price|score|weather|forecast)\b",
    "explain": r"\b(explain|why|compare|pros and cons|difference between|should i)\b",
}
_HINGLISH = re.compile(
    r"\b(kya|hai|hain|kaise|kyun|kyu|mujhe|nahi|karo|karte|karna|kar|batao|mera|meri|tum|aap|kuch|bhai|chahiye|"
    r"hoga|hogi|kal|aaj|baarish|barish|likho|kavita|kitna|kitni|ka|ki|ko|ek|chhoti|sahi|tarika|banane|wala|wali)\b",
    re.I)


def _words(q: str) -> int:
    return len(q.split())


def slices_for(entry: dict) -> list[str]:
    """Which slices an entry falls into (independent of the router's answer)."""
    q, out = entry["query"], []
    has_history = bool(entry.get("history"))
    if has_history:
        out.append("multi_turn")
        if _words(q) <= 8 or _FOLLOW_START.search(q) or _PRONOUN.search(q):
            out.append("follow_up")
    if _words(q) <= 4:
        out.append("short")
    if _URL.search(q):
        out.append("url")
    if _DIGIT.search(q) and entry["route"] != "MATH":
        out.append("numbers_not_math")
    if sum(bool(re.search(p, q, re.I)) for p in _INTENT_GROUPS.values()) >= 2:
        out.append("mixed_intent")
    letters = [c for c in q if c.isalpha()]
    if (letters and sum(not c.isascii() for c in letters) / len(letters) > 0.3) or len(_HINGLISH.findall(q)) >= 2:
        out.append("non_english")
    return out


SLICES = ("multi_turn", "follow_up", "short", "url", "numbers_not_math", "mixed_intent", "non_english")


# ── blame: exact per-block decomposition of the learned router's margin ──────
def train_mean(protos: dict[str, list[str]], corpus: list[dict], splits: dict[str, str]):
    """Mean feature vector of the trainer's training set (train split + prototypes) — the
    StandardScaler mean that train_router folds into the bias."""
    import numpy as np

    from router.features import features_for_body

    bodies = [entry_body(e) for e in corpus if splits[e["id"]] == "train" and e["query"]]
    bodies += [{"messages": [{"role": "user", "content": p}]} for phrases in protos.values() for p in phrases]
    X = [v for v in (features_for_body(b, protos)[0] for b in bodies) if v is not None]
    return np.mean(np.array(X), axis=0)


def blame(vec, predicted: str, gold: str, mu=None) -> dict[str, float]:
    """Contribution of each feature block to logit(predicted) − logit(gold), relative to the
    average training query (mu). Positive = pushed toward the wrong route. With the class
    prior, sums exactly to the margin (before temperature)."""
    import numpy as np

    from router import learned
    from router.features import EMBEDDING_DIM, FLAGS, ROUTES as FROUTES, SCORE_BLOCKS

    m = learned._model
    p, g = FROUTES.index(predicted), FROUTES.index(gold)
    x = np.asarray(vec, dtype=np.float32)
    mu = np.zeros_like(x) if mu is None else np.asarray(mu, dtype=np.float32)
    wd = m["W"][p] - m["W"][g]
    d = wd * (x - mu)
    out = {"embedding": float(d[:EMBEDDING_DIM].sum())}
    i = EMBEDDING_DIM
    for block in SCORE_BLOCKS:
        out[block] = float(d[i:i + len(FROUTES)].sum())
        i += len(FROUTES)
    out["flags"] = float(d[i:i + len(FLAGS)].sum())
    i += len(FLAGS)
    out["length"] = float(d[i:].sum())
    out["class prior"] = float(m["b"][p] - m["b"][g] + wd @ mu)
    return out


# ── run ──────────────────────────────────────────────────────────────────────
def _init():
    os.environ.setdefault("SEMANTIC_V2_ENABLED", "true")
    os.environ.setdefault("LEARNED_ROUTER_ENABLED", "true")
    os.environ.setdefault("RERANKER_ENABLED", "false")
    from config.settings import settings
    from router import embeddings, learned
    from router.router import _ensure_prototypes
    from router.trace import init_buffer

    init_buffer(10)
    embeddings.init(settings.EMBEDDING_MODEL)
    embeddings.build_prototype_centroids(_ensure_prototypes())
    if not learned.load(settings.LEARNED_ROUTER_PATH):
        raise SystemExit("learned router model failed to load — retrain: uv run python -m devtools.train_router")
    return settings


async def analyse(entries: list[dict], mu=None) -> list[dict]:
    from config.settings import settings
    from router import learned
    from router.features import features_for_body
    from router.router import _ensure_prototypes, classify

    protos = _ensure_prototypes()
    rows = []
    for e in entries:
        body = entry_body(e)
        plan = await classify(body)
        td = getattr(plan, "_trace_dict", None) or {}
        gold = e["route"]
        if settings.TASK_ROUTES_ENABLED:           # SEARCH/WEATHER label = GENERAL task + live need
            from router.live import fold_route
            gold = fold_route(gold)[0]
        r = {
            "id": e["id"], "query": e["query"], "history": bool(e.get("history")), "real": is_real(e),
            "gold": gold, "pred": plan.route, "band": plan.confidence_band,
            "conf": round(float(plan.confidence), 3), "method": plan.method,
            "correct": plan.route == gold, "slices": slices_for(e),
            "live_gold": e["route"] in ("SEARCH", "WEATHER"), "live": getattr(plan, "live", None),
        }
        if plan.method == "learned":
            vec, _ = features_for_body(body, protos, settings.CONTEXT_WINDOW_SIZE)
            probs = learned.predict(vec)
            if settings.TASK_ROUTES_ENABLED:
                from router.live import fold_probs
                probs = fold_probs(probs, settings.LIVE_THRESHOLD)[0]
            r["top2"] = sorted(probs, key=probs.get, reverse=True)[:2]
            r["p_gold"] = probs[gold]
            # LOW band falls back to GENERAL; blame the model's own argmax vs gold
            argmax = r["top2"][0]
            if not r["correct"] and argmax != gold and not settings.TASK_ROUTES_ENABLED:
                r["blame"] = blame(vec, argmax, gold, mu)     # per-signal blame is for the 7-way model
        elif plan.method == "lock" and not r["correct"]:
            r["lock_rule"] = ((td.get("lock") or {}).get("fired")) or "lock"
        rows.append(r)
    return rows


def summarise(rows: list[dict]) -> dict:
    n = len(rows)
    errors = [r for r in rows if not r["correct"]]
    err_rate = len(errors) / n if n else 0.0
    conf = Counter((r["gold"], r["pred"]) for r in rows)
    pairs = Counter((r["gold"], r["pred"]) for r in errors)

    slices = {}
    for s in SLICES:
        sr = [r for r in rows if s in r["slices"]]
        if not sr:
            continue
        se = sum(not r["correct"] for r in sr)
        slices[s] = {"n": len(sr), "accuracy": round(1 - se / len(sr), 3), "errors": se,
                     "excess_errors": round(se - len(sr) * err_rate, 1)}

    pushers = Counter()
    for r in errors:
        if "blame" in r:
            top = max(r["blame"], key=r["blame"].get)
            pushers[top] += 1
        elif "lock_rule" in r:
            pushers["lock"] += 1
        elif r["method"] == "learned":
            pushers["low-band fallback to GENERAL" if r["band"] == "LOW" else "learned (task routes; not attributed)"] += 1
        else:
            pushers[r["method"]] += 1

    unsure = [r for r in rows if r["band"] in ("MEDIUM", "LOW")]
    top2 = [r for r in errors if "top2" in r]
    return {
        "n": n, "accuracy": round(1 - err_rate, 4), "errors": len(errors),
        "confidently_wrong": sum(r["band"] in ("HIGH", "LOCK") for r in errors),
        "unsure": {"n": len(unsure), "accuracy": round(sum(r["correct"] for r in unsure) / len(unsure), 3) if unsure else None},
        "gold_in_top2_of_errors": round(sum(r["gold"] in r["top2"] for r in top2) / len(top2), 3) if top2 else None,
        "confusion": {f"{g}→{p}": c for (g, p), c in sorted(conf.items())},
        "pairs": [{"gold": g, "pred": p, "count": c} for (g, p), c in pairs.most_common()],
        "slices": dict(sorted(slices.items(), key=lambda kv: -kv[1]["excess_errors"])),
        "pushed_by": dict(pushers.most_common()),
    }


# ── report ───────────────────────────────────────────────────────────────────
def confusion_grid(rows: list[dict], gold_key: str = "gold", pred_key: str = "pred") -> list[str]:
    """Markdown gold × predicted grid (rows = gold). Shared with the eval report."""
    routes = [r for r in ROUTES if any(x[gold_key] == r or x[pred_key] == r for x in rows)]
    c = Counter((x[gold_key], x[pred_key]) for x in rows)
    lines = ["| gold ↓ / predicted → | " + " | ".join(r[:5] for r in routes) + " | recall |",
             "|---|" + "---|" * (len(routes) + 1)]
    for g in routes:
        tot = sum(c[(g, p)] for p in routes)
        if not tot:
            continue
        cells = [f"**{c[(g, p)]}**" if g == p else (str(c[(g, p)]) if c[(g, p)] else "·") for p in routes]
        lines.append(f"| {g} | " + " | ".join(cells) + f" | {c[(g, g)] / tot:.2f} |")
    return lines


def write_report(rows: list[dict], summ: dict, label: str, path: Path) -> None:
    L = [f"# Routing error analysis — {label}\n"]
    if "synthetic" in label or "probes" in label:
        L.append("> **Provisional.** Synthetic (hand-written + generated) queries. Real traffic will differ; "
                 "re-run once real-dev has ≥30 labelled queries.\n")
    L.append(f"**N** {summ['n']} · **accuracy** {summ['accuracy']:.1%} · **errors** {summ['errors']} "
             f"(confidently wrong: {summ['confidently_wrong']}) · **MEDIUM/LOW** "
             + (f"{summ['unsure']['accuracy']:.1%} of {summ['unsure']['n']}" if summ["unsure"]["n"] else "none")
             + (f" · **gold in top-2 of learned errors** {summ['gold_in_top2_of_errors']:.0%}" if summ["gold_in_top2_of_errors"] is not None else "")
             + "\n")
    L.append("## Confusion matrix\n")
    L += confusion_grid(rows)
    L.append("\n## Confusion pairs (errors only)\n")
    L.append("| gold → predicted | errors | share |")
    L.append("|---|---|---|")
    for p in summ["pairs"]:
        L.append(f"| {p['gold']} → {p['pred']} | {p['count']} | {p['count'] / max(summ['errors'], 1):.0%} |")
    L.append("\n## Slices (ranked by excess errors)\n")
    L.append("Excess errors = errors in the slice minus what the overall error rate predicts for its size.\n")
    L.append("| slice | N | accuracy | errors | excess |")
    L.append("|---|---|---|---|---|")
    for s, v in summ["slices"].items():
        L.append(f"| {s} | {v['n']} | {v['accuracy']:.1%} | {v['errors']} | {v['excess_errors']:+} |")
    L.append("\n## What pushed the misroutes\n")
    L.append("Largest contributor to the wrong route's margin over the right one (learned router), or the lock rule.\n")
    L.append("| signal | misroutes |")
    L.append("|---|---|")
    for k, v in summ["pushed_by"].items():
        L.append(f"| {k} | {v} |")
    L.append("\n## Misroutes (confidently wrong first)\n")
    L.append("| query | gold | pred | band | conf | slices | pushed by |")
    L.append("|---|---|---|---|---|---|---|")
    errs = sorted((r for r in rows if not r["correct"]), key=lambda r: (r["band"] not in ("HIGH", "LOCK"), -r["conf"]))
    for r in errs:
        q = r["query"][:70].replace("|", "\\|").replace("\n", " ")
        why = r.get("lock_rule") or (", ".join(f"{k} {v:+.2f}" for k, v in sorted(r["blame"].items(), key=lambda kv: -kv[1])[:2])
                                     if "blame" in r else ("LOW → GENERAL" if r["band"] == "LOW" else r["method"]))
        L.append(f"| {('↩ ' if r['history'] else '') + q} | {r['gold']} | {r['pred']} | {r['band']} | {r['conf']:.2f} | "
                 f"{', '.join(r['slices']) or '·'} | {why} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def load_probes() -> list[dict]:
    import yaml
    out: list[dict] = []
    for f in sorted(PROBES_DIR.glob("*.yaml")):
        out.extend(yaml.safe_load(f.read_text(encoding="utf-8")) or [])
    return out


def select(corpus: list[dict], splits: dict[str, str], split: str, source: str) -> tuple[list[dict], str]:
    if source == "probes":
        return load_probes(), "slice probes (tests/eval/probes, never trained on)"
    if split == "test":
        raise SystemExit("refusing to analyse the test split — it is report-only (use dev)")
    real = [e for e in corpus if is_real(e) and splits[e["id"]] == split]
    if source == "auto":
        source = "real" if len(real) >= MIN_REAL_FOR_AUTO else "synthetic"
    if source == "real":
        return real, f"real-{split} (source: observed)"
    pool = [e for e in corpus if splits[e["id"]] == split and (source == "all" or not is_real(e))]
    return pool, f"{'synthetic' if source == 'synthetic' else 'all'} {split} split"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=("dev", "train", "test"), default="dev")
    ap.add_argument("--source", choices=("auto", "real", "synthetic", "all", "probes"), default="auto")
    ap.add_argument("--out", type=Path, default=REPORT)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    _init()
    corpus = load_corpus()
    splits = assign_splits(corpus, find_leaks(corpus, load_prototypes()))
    entries, label = select(corpus, splits, args.split, args.source)
    if not entries:
        print(f"no entries for {label}")
        return 1
    mu = train_mean(load_prototypes(), corpus, splits)
    rows = asyncio.run(analyse(entries, mu))
    summ = summarise(rows)
    write_report(rows, summ, label, args.out)
    if args.json:
        print(json.dumps({"label": label, **summ, "rows": rows}, indent=2))
        return 0
    print(f"{label}: N={summ['n']} accuracy={summ['accuracy']:.1%} errors={summ['errors']} "
          f"(confidently wrong {summ['confidently_wrong']})")
    print("top confusions: " + ", ".join(f"{p['gold']}→{p['pred']} {p['count']}" for p in summ["pairs"][:5]))
    print("slices by excess errors: " + ", ".join(f"{s} {v['accuracy']:.0%} (n={v['n']}, {v['excess_errors']:+})"
                                                  for s, v in summ["slices"].items()))
    print("pushed by: " + ", ".join(f"{k} {v}" for k, v in summ["pushed_by"].items()))
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
