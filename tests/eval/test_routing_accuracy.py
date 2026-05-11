"""
Krishna Runtime — eval harness (Phase 3)
Runs classify() against the full labeled corpus.
Produces JSON + Markdown reports. This test always passes —
assertion lives in test_no_regression.py.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from router.router import classify
from tests.helpers import build_chat_body

REPORTS_DIR = Path(__file__).parent / "reports"


def _build_body(entry: dict) -> dict:
    history = entry.get("history")
    if history:
        pairs = [(m["role"], m["content"]) for m in history]
    else:
        pairs = None
    return build_chat_body(entry["query"], history=pairs, stream=False)


def _write_markdown(report: dict) -> None:
    lines: list[str] = []
    lines.append("# Krishna Runtime — Routing Eval Report\n")
    lines.append(f"**Generated:** {report['timestamp']}")
    lines.append(f"**Corpus size:** {report['corpus_size']}")
    overall = report["overall"]
    lines.append(f"**Overall accuracy:** {overall['accuracy']:.1%} ({overall['correct']}/{overall['total']})\n")

    lines.append("## Per-route metrics\n")
    lines.append("| Route | Precision | Recall | F1 | Support |")
    lines.append("|-------|-----------|--------|----|---------|")
    for route, m in sorted(report["per_route"].items()):
        lines.append(f"| {route} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |")

    if report.get("stability_metrics"):
        sm = report["stability_metrics"]
        lines.append("\n## Stability metrics\n")
        lines.append(f"- **Precision@Confident (HIGH band):** {sm['precision_at_confident']:.1%}")
        lines.append(f"- **GENERAL false-positive rate:** {sm['general_fpr']:.1%}")
        lines.append(f"- **HIGH-band coverage:** {sm['high_band_coverage']:.1%}")
        lines.append("\n### Recall per route\n")
        lines.append("| Route | Recall |")
        lines.append("|-------|--------|")
        for route, recall in sorted(sm.get("recall_per_route", {}).items()):
            lines.append(f"| {route} | {recall:.3f} |")

    if report.get("per_band"):
        lines.append("\n## Per-band accuracy\n")
        lines.append("| Band | Accuracy | Count |")
        lines.append("|------|----------|-------|")
        for band, b in report["per_band"].items():
            lines.append(f"| {band} | {b['accuracy']:.1%} | {b['count']} |")

    lines.append("\n## Confusion matrix\n")
    lines.append("| Expected → Actual | Count |")
    lines.append("|-------------------|-------|")
    for key, count in sorted(report["confusion"].items(), key=lambda x: -x[1]):
        lines.append(f"| {key} | {count} |")

    if report.get("misroutes"):
        lines.append(f"\n## Misroutes ({len(report['misroutes'])})\n")
        lines.append("| ID | Query | Expected | Actual | Confidence |")
        lines.append("|----|-------|----------|--------|------------|")
        for m in report["misroutes"]:
            q = m["query"][:50].replace("|", "\\|")
            lines.append(f"| {m['id']} | {q} | {m['expected']} | {m['actual']} | {m['confidence']:.3f} |")

    (REPORTS_DIR / "latest.md").write_text("\n".join(lines) + "\n")


@pytest.mark.asyncio
async def test_routing_accuracy(corpus: list[dict]) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    results: list[dict] = []

    for entry in corpus:
        body = _build_body(entry)
        plan = await classify(body)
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

    per_band: dict[str, dict] = {}
    for band in ("LOCK", "HIGH", "MEDIUM", "LOW"):
        band_results = [r for r in results if r.get("expected_band") == band]
        if band_results:
            per_band[band] = {
                "accuracy": round(sum(1 for r in band_results if r["correct"]) / len(band_results), 3),
                "count": len(band_results),
            }

    confusion: dict[str, int] = {}
    for r in results:
        key = f"{r['expected_route']}→{r['actual_route']}"
        confusion[key] = confusion.get(key, 0) + 1

    misroutes = [r for r in results if not r["correct"]]

    # ── Stability metrics ────────────────────────────────────────────────────
    high_band = [r for r in results if r["actual_band"] == "HIGH"]
    precision_at_confident = (
        sum(1 for r in high_band if r["correct"]) / len(high_band)
        if high_band else 0.0
    )

    non_general_routes = sorted(set(r["expected_route"] for r in results) - {"GENERAL"})
    recall_per_route: dict[str, float] = {}
    for route in non_general_routes:
        expected = [r for r in results if r["expected_route"] == route]
        if expected:
            recall_per_route[route] = sum(1 for r in expected if r["actual_route"] == route) / len(expected)

    general_predictions = [r for r in results if r["actual_route"] == "GENERAL"]
    general_fpr = (
        sum(1 for r in general_predictions if r["expected_route"] != "GENERAL") / len(general_predictions)
        if general_predictions else 0.0
    )

    high_band_coverage = len(high_band) / total if total else 0.0

    stability_metrics = {
        "precision_at_confident": round(precision_at_confident, 4),
        "recall_per_route": {r: round(v, 4) for r, v in recall_per_route.items()},
        "general_fpr": round(general_fpr, 4),
        "high_band_coverage": round(high_band_coverage, 4),
    }

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M"),
        "corpus_size": total,
        "overall": {"accuracy": round(accuracy, 4), "correct": correct, "total": total},
        "per_route": per_route,
        "per_band": per_band,
        "stability_metrics": stability_metrics,
        "confusion": confusion,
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

    (REPORTS_DIR / "latest.json").write_text(json.dumps(report, indent=2) + "\n")
    _write_markdown(report)
