"""Answer quality: is the answer right, for a bare model and through Krishna?

    uv run python -m devtools.eval_answers --system llama3.2:3b            # bare model, dev split
    uv run python -m devtools.eval_answers --system krishna --set CHECK_ENABLED=true --set CHECK_LEVEL=full
    uv run python -m devtools.eval_answers --report                        # compare everything cached
    ... --suite math,code,facts  --split dev|test  --sample N

Needs Ollama; the code suite (and code checks) also need the tool service with its sandbox.
Krishna runs in-process with KRISHNA_PROFILE (default laptop-cpu), so no server is needed and
the dev trace log isn't written to.

Data: tests/eval/answers/*.yaml, split by a stable hash. dev is for decisions (retries, voting,
checker rules); test is only reported. Answers are cached in test-reports/answers/ per system,
settings and runtime source, so an interrupted run resumes and code changes re-run.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "tests" / "eval" / "answers"
CACHE = ROOT / "test-reports" / "answers"
SUITES = ("math", "code", "facts")
OLLAMA = "http://localhost:11434"
TOOLS = "http://localhost:11436"
MAX_TOKENS = 1024
_SOURCES = ("check", "pipeline", "router", "routes", "config")


# ── data ─────────────────────────────────────────────────────────────────────
def split_of(item_id: str) -> str:
    """Nothing is trained on these, so half dev, half test."""
    return "dev" if int(hashlib.sha1(item_id.encode()).hexdigest(), 16) % 2 else "test"


def load(suite: str, split: str | None = None) -> list[dict]:
    rows = yaml.safe_load((DATA / f"{suite}.yaml").read_text())
    return [{**r, "suite": suite} for r in rows if split is None or split_of(r["id"]) == split]


def prompt(item: dict) -> str:
    if item["suite"] == "math":
        return f'{item["question"]}\nEnd with a last line in the form "Answer: <number>".'
    if item["suite"] == "facts":
        return ("Answer the question using only the text below. If the text doesn't contain the answer, say that "
                f'it is not mentioned.\n\n{item["passage"]}\n\nQuestion: {item["question"]}')
    return item["question"]


# ── grading ──────────────────────────────────────────────────────────────────
def grade_math(item: dict, answer: str) -> bool:
    from check.math import final_number
    got = final_number(answer)
    # answers with decimals may be rounded to two places; whole numbers must match
    return got is not None and abs(got - item["answer"]) <= (0.0051 if item["answer"] % 1 else 1e-6)


def _has(text: str, phrase: str) -> bool:
    if phrase.startswith("n't") or not phrase.isascii():
        return phrase in text
    left = r"(?<![\w.])" if phrase[0].isalnum() else ""
    # short words and numbers must stand alone; longer phrases may be inflected (specif → specified)
    right = r"(?![\w]|\.\d)" if len(phrase) <= 4 else ""
    return re.search(left + re.escape(phrase) + right, text) is not None


def grade_facts(item: dict, answer: str) -> bool:
    text = answer.lower().replace("’", "'")
    return all(any(_has(text, p) for p in group) for group in item["expect"]) and \
        not any(_has(text, p) for p in item.get("forbid", []))


def test_program(item: dict, code: str) -> str:
    return code + "\n\n" + "\n".join(f"assert {t}" for t in item["tests"]) + "\nprint('ALL_TESTS_PASSED')\n"


async def grade_code(item: dict, answer: str, client) -> bool | None:
    """None when the sandbox is unavailable (never counted as wrong)."""
    from check.code import python_blocks
    blocks = [b for b in python_blocks(answer) if f"def {item['function']}" in b]
    if not blocks:
        return False
    r = await client.post(f"{TOOLS}/execute", timeout=60,
                          json={"name": "run_python", "arguments": {"code": test_program(item, blocks[0])}, "caller": "eval"})
    res = r.json()
    if (res.get("data") or {}).get("exit_code") is None:
        return None
    return bool(res["ok"]) and "ALL_TESTS_PASSED" in res["content"]


# ── systems ──────────────────────────────────────────────────────────────────
def source_hash() -> str:
    h = hashlib.sha1()
    for d in _SOURCES:
        for f in sorted((ROOT / d).rglob("*")):
            if f.suffix in (".py", ".yaml", ".npz") and "__pycache__" not in f.parts:
                h.update(f.read_bytes())
    return h.hexdigest()[:8]


def cache_path(system: str, sets: list[str]) -> Path:
    name = system.replace("/", "_").replace(":", "-")
    if system == "krishna":
        name += "".join("+" + s.replace("=", "-") for s in sorted(sets)) + "@" + source_hash()
    return CACHE / f"{name}.jsonl"


def read_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}


def krishna_client(sets: list[str]):
    """Krishna in-process. Environment is set before config.settings is first imported."""
    os.environ.setdefault("KRISHNA_PROFILE", "laptop-cpu")
    os.environ.update({"TRACE_LOG_PATH": "", "DASHBOARD_ENABLED": "false", "LOG_LEVEL": "WARNING"})
    os.environ.update(s.split("=", 1) for s in sets)
    from fastapi.testclient import TestClient

    from main import app
    return TestClient(app)


def ask(client, url: str, body: dict) -> tuple[dict, float]:
    t0 = time.perf_counter()
    r = client.post(url, json=body, timeout=900)
    r.raise_for_status()
    return r.json(), round(time.perf_counter() - t0, 2)


async def run(system: str, sets: list[str], items: list[dict]) -> Path:
    import httpx
    path = cache_path(system, sets)
    path.parent.mkdir(parents=True, exist_ok=True)
    done = read_cache(path)
    todo = [i for i in items if i["id"] not in done]
    print(f"{path.name}: {len(items) - len(todo)} cached, {len(todo)} to run", flush=True)
    if not todo:
        return path
    krishna = krishna_client(sets) if system == "krishna" else None
    client = krishna.__enter__() if krishna else httpx.Client()
    try:
        async with httpx.AsyncClient() as tools:
            for n, item in enumerate(todo, 1):
                body = {"model": system, "stream": False, "messages": [{"role": "user", "content": prompt(item)}],
                        "options": {"num_predict": MAX_TOKENS}}
                if krishna:
                    data, seconds = await asyncio.to_thread(ask, client, "/api/chat", body)
                    trace = client.get("/api/krishna/debug", params={"n": 1}).json()
                    trace = (trace.get("traces") or [{}])[0] if isinstance(trace, dict) else trace[0]
                    check = (trace.get("execution") or {}).get("check")
                    extra = {"route": trace.get("final_route"), "check": check}
                else:
                    body["options"] |= {"temperature": 0, "seed": 0}
                    if "qwen3" in system:
                        body["think"] = False
                    data, seconds = await asyncio.to_thread(ask, client, f"{OLLAMA}/api/chat", body)
                    extra = {}
                from check.runner import strip_footers
                msg = {"role": "assistant", "content": (data.get("message") or {}).get("content", "")}
                strip_footers({"messages": [msg]})             # grade the answer, not Krishna's note under it
                answer = msg["content"]
                ok = (await grade_code(item, answer, tools) if item["suite"] == "code"
                      else {"math": grade_math, "facts": grade_facts}[item["suite"]](item, answer))
                if ok is None:
                    print("✗ the sandbox isn't available: start the tool service, then run again")
                    return path
                row = {"id": item["id"], "suite": item["suite"], "ok": ok, "seconds": seconds, "model": data.get("model"),
                       "tokens": data.get("eval_count"), "cut": data.get("done_reason") == "length", **extra, "answer": answer}
                with path.open("a") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"  {n}/{len(todo)} {'✓' if ok else '✗'} {item['id']}  {seconds}s", flush=True)
    finally:
        if krishna:
            krishna.__exit__(None, None, None)
        else:
            client.close()
    return path


async def regrade() -> None:
    """Re-score every cached answer after a grader or checker change (no model calls)."""
    import httpx
    from check.math import check
    items = {i["id"]: i for s in SUITES for i in load(s)}
    async with httpx.AsyncClient() as tools:
        for path in sorted(CACHE.glob("*.jsonl")):
            rows, changed = list(read_cache(path).values()), []
            for r in rows:
                item = items[r["id"]]
                ok = (await grade_code(item, r["answer"], tools) if r["suite"] == "code"
                      else {"math": grade_math, "facts": grade_facts}[r["suite"]](item, r["answer"]))
                if ok is None:
                    raise SystemExit("✗ the sandbox isn't available: start the tool service")
                if ok != r["ok"]:
                    changed.append(f"{r['id']} → {'✓' if ok else '✗'}")
                r["ok"] = ok
                if (r.get("check") or {}).get("checker") == "arithmetic":
                    r["check"] = {**r["check"], **check(r["answer"]).to_dict()}
            path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            print(path.stem, "changed:", ", ".join(changed) or "nothing")


# ── reports ──────────────────────────────────────────────────────────────────
def paired_ci(a: list[bool], b: list[bool], n_boot: int = 4000) -> tuple[float, float, float]:
    """Mean of (b − a) with its 95% paired-bootstrap interval."""
    import numpy as np
    d = np.array(b, dtype=float) - np.array(a, dtype=float)
    boots = d[np.random.default_rng(0).integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def report(split: str) -> list[str]:
    ids = {s: {i["id"] for i in load(s, split)} for s in SUITES}
    systems = {p.stem: read_cache(p) for p in sorted(CACHE.glob("*.jsonl"))}
    L = [f"# Answer quality — {split} split\n",
         "| System | " + " | ".join(f"{s} ({len(ids[s])})" for s in SUITES) + " | median s | median tokens |",
         "|---|" + "---|" * (len(SUITES) + 2)]
    for name, rows in systems.items():
        mine = [r for r in rows.values() if any(r["id"] in ids[s] for s in SUITES)]
        if not mine:
            continue
        cells = []
        for s in SUITES:
            rs = [r for r in mine if r["id"] in ids[s]]
            cells.append(f"{sum(r['ok'] for r in rs)}/{len(rs)}" + (f" ({sum(r['ok'] for r in rs) / len(rs):.0%})" if rs else ""))
        med = lambda k: sorted(r[k] or 0 for r in mine)[len(mine) // 2]  # noqa: E731
        L.append(f"| {name} | " + " | ".join(cells) + f" | {med('seconds'):.1f} | {med('tokens')} |")

    for k in [n for n in systems if n.startswith("krishna")]:
        for bare in [n for n in systems if not n.startswith("krishna")]:
            both = [i for s in SUITES for i in ids[s] if i in systems[k] and i in systems[bare]]
            if len(both) >= 10:
                m, lo, hi = paired_ci([systems[bare][i]["ok"] for i in both], [systems[k][i]["ok"] for i in both])
                L.append(f"\n{k} − {bare}: {m:+.1%} [{lo:+.1%}, {hi:+.1%}] on {len(both)} shared items")

    L += ["\n## Arithmetic check, run on every cached maths answer\n",
          "| System | answers | judged | false alarms on right answers | wrong answers flagged |", "|---|---|---|---|---|"]
    from check.math import check
    for name, rows in systems.items():
        rs = [r for r in rows.values() if r["id"] in ids["math"]]
        if not rs:
            continue
        st = [(r["ok"], check(r["answer"]).status) for r in rs]
        right, wrong = [s for o, s in st if o], [s for o, s in st if not o]
        L.append(f"| {name} | {len(rs)} | {sum(s != 'skipped' for _, s in st)} | {right.count('failed')}/{len(right)} | "
                 f"{wrong.count('failed')}/{len(wrong)} |")
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", help="an Ollama model tag, or 'krishna'")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="NAME=VALUE", help="Krishna setting")
    ap.add_argument("--suite", default=",".join(SUITES))
    ap.add_argument("--split", choices=("dev", "test"), default="dev")
    ap.add_argument("--sample", type=int, default=0, help="first N items per suite")
    ap.add_argument("--ids", default="", help="only these comma-separated item ids")
    ap.add_argument("--regrade", action="store_true", help="re-score cached answers after a grader change")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args(argv)
    if args.system:
        items = [i for s in args.suite.split(",") for i in load(s, args.split)[:args.sample or None]]
        items = [i for i in items if not args.ids or i["id"] in args.ids.split(",")]
        asyncio.run(run(args.system, args.sets, items))
    if args.regrade:
        asyncio.run(regrade())
    if args.report or not (args.system or args.regrade):
        print("\n".join(report(args.split)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
