#!/usr/bin/env python3
"""
Krishna Runtime — eval report CLI (Phase 3)
Runs the routing corpus through classify() and prints a summary.

Usage:
    python scripts/eval_report.py                  # run eval and print summary
    python scripts/eval_report.py --json            # print full JSON report
    python scripts/eval_report.py --misroutes-only  # print only misroutes
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from config.settings import settings
from router.router import classify
from router.trace import init_buffer
from tests.helpers import build_chat_body

CORPUS_DIR = Path(__file__).resolve().parent.parent / "tests" / "eval" / "corpus"
REPORTS_DIR = Path(__file__).resolve().parent.parent / "tests" / "eval" / "reports"


def load_corpus() -> list[dict]:
    entries: list[dict] = []
    for f in sorted(CORPUS_DIR.glob("*.yaml")):
        with f.open() as fh:
            data = yaml.safe_load(fh) or []
            entries.extend(data)
    return entries


def run_eval(corpus: list[dict]) -> dict:
    results: list[dict] = []

    for entry in corpus:
        history = entry.get("history")
        pairs = [(m["role"], m["content"]) for m in history] if history else None
        body = build_chat_body(entry["query"], history=pairs, stream=False)
        plan = classify(body)
        results.append({
            "id": entry["id"],
            "query": entry["query"][:80],
            "expected_route": entry["route"],
            "actual_route": plan.route,
            "expected_band": entry.get("band"),
            "actual_band": plan.confidence_band,
            "confidence": plan.confidence,
            "correct": plan.route == entry["route"],
        })

    correct = sum(1 for r in results if r["correct"])
    total = len(results)
    accuracy = correct / total if total else 0

    per_route: dict[str, dict] = {}
    routes = sorted(set(r["expected_route"] for r in results))
    for route in routes:
        tp = sum(1 for r in results if r["expected_route"] == route and r["actual_route"] == route)
        fp = sum(1 for r in results if r["expected_route"] != route and r["actual_route"] == route)
        fn = sum(1 for r in results if r["expected_route"] == route and r["actual_route"] != route)
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        support = sum(1 for r in results if r["expected_route"] == route)
        per_route[route] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "support": support,
        }

    misroutes = [r for r in results if not r["correct"]]

    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M"),
        "corpus_size": total,
        "overall": {"accuracy": round(accuracy, 4), "correct": correct, "total": total},
        "per_route": per_route,
        "misroutes": [
            {
                "id": r["id"],
                "query": r["query"],
                "expected": r["expected_route"],
                "actual": r["actual_route"],
                "confidence": r["confidence"],
            }
            for r in misroutes
        ],
    }


def print_summary(report: dict) -> None:
    overall = report["overall"]
    print(f"\nOverall accuracy: {overall['accuracy']:.1%} ({overall['correct']}/{overall['total']})\n")

    print(f"{'Route':<12} {'P':>6} {'R':>6} {'F1':>6} {'N':>5}")
    print("-" * 38)
    for route, m in sorted(report["per_route"].items()):
        print(f"{route:<12} {m['precision']:>6.3f} {m['recall']:>6.3f} {m['f1']:>6.3f} {m['support']:>5}")

    if report["misroutes"]:
        print(f"\nMisroutes ({len(report['misroutes'])}):")
        for m in report["misroutes"]:
            q = m["query"][:55]
            print(f"  {m['id']:<30} {m['expected']:<10} → {m['actual']:<10} ({m['confidence']:.2f})  {q}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Krishna Runtime eval report")
    parser.add_argument("--json", action="store_true", help="Print full JSON report")
    parser.add_argument("--misroutes-only", action="store_true", help="Print only misroutes")
    parser.add_argument("--save", action="store_true", help="Save report to tests/eval/reports/")
    args = parser.parse_args()

    init_buffer(100)
    if settings.SEMANTIC_V2_ENABLED:
        from router.embeddings import init as init_embeddings
        init_embeddings(settings.EMBEDDING_MODEL)
    corpus = load_corpus()
    report = run_eval(corpus)

    if args.json:
        print(json.dumps(report, indent=2))
    elif args.misroutes_only:
        for m in report["misroutes"]:
            print(f"{m['id']}: {m['expected']} → {m['actual']} ({m['confidence']:.2f}) | {m['query']}")
    else:
        print_summary(report)

    if args.save:
        REPORTS_DIR.mkdir(exist_ok=True)
        (REPORTS_DIR / "latest.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"\nReport saved to {REPORTS_DIR / 'latest.json'}")


if __name__ == "__main__":
    main()
