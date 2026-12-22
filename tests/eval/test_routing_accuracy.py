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

from config.settings import settings
from devtools.error_analysis import confusion_grid
from devtools.eval_data import SPLITS, assign_splits, find_leaks, is_real, load_prototypes
from router.live import LIVE_ROUTES, fold_route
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
    lines.append(f"**Overall accuracy:** {overall['accuracy']:.1%} ({overall['correct']}/{overall['total']})")
    lines.append(f"**Config:** {report.get('config')}  ·  **Leaked (forced to train):** {report.get('leakage', {}).get('count')}\n")

    if report.get("splits"):
        lines.append("## Per split (test = held out; report this one)\n")
        lines.append("| Split | Accuracy | N | HIGH-band precision | ECE |")
        lines.append("|-------|----------|---|---------------------|-----|")
        for name, m in report["splits"].items():
            lines.append(
                f"| {name} | {m['overall']['accuracy']:.1%} | {m['overall']['total']} | "
                f"{m['stability_metrics']['precision_at_confident']:.1%} | {m['calibration']['ece']:.3f} |"
            )
        lines.append("\n### Calibration (all splits, locks excluded)\n")
        lines.append("| Confidence | N | Mean conf | Accuracy |")
        lines.append("|------------|---|-----------|----------|")
        for b in report["calibration"]["bins"]:
            lines.append(f"| {b['bin']} | {b['count']} | {b['mean_conf']:.3f} | {b['accuracy']:.1%} |")
        lines.append("")

    if report.get("live"):
        lines.append("## Live-info need (TASK_ROUTES_ENABLED; gold = SEARCH/WEATHER label)\n")
        lines.append("| Split | Precision | Recall | FP | FN |")
        lines.append("|-------|-----------|--------|----|----|")
        for name, m in report["live"].items():
            lines.append(f"| {name} | {m['precision']} | {m['recall']} | {m['fp']} | {m['fn']} |")
        lines.append("")

    real = report.get("real") or {}
    lines.append("## Real queries (source: observed) — phase 5 scoreboard\n")
    if not real.get("count"):
        lines.append("_None yet. Label some: `devtools.label import` / `import-traces`, or the dashboard buttons._\n")
    else:
        lines.append("Report real-test; real-dev is for tuning. Small N means wide error bars.\n")
        lines.append("| Split | Accuracy | N | MEDIUM/LOW acc (N) | GENERAL recall |")
        lines.append("|-------|----------|---|--------------------|----------------|")
        for name, m in {**real["splits"], "all": real["all"]}.items():
            if not m["overall"]["total"]:
                continue
            unsure = m.get("unsure") or {}
            ug = m["per_route"].get("GENERAL", {}).get("recall")
            lines.append(
                f"| real-{name} | {m['overall']['accuracy']:.1%} | {m['overall']['total']} | "
                + (f"{unsure['accuracy']:.1%} ({unsure['count']})" if unsure.get("count") else "—")
                + f" | {'—' if ug is None else f'{ug:.3f}'} |"
            )
        if real.get("misroutes"):
            lines.append("\n| Real misroute | Split | Expected | Actual | Conf |")
            lines.append("|---|---|---|---|---|")
            for m in real["misroutes"]:
                q = m["query"][:60].replace("|", "\\|")
                lines.append(f"| {q} | {m['split']} | {m['expected']} | {m['actual']} | {m['confidence']:.3f} |")
        lines.append("")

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

    for name, grid in (report.get("grids") or {}).items():
        lines.append(f"\n## Confusion matrix — {name}\n")
        lines += grid

    lines.append("\n## Confusion counts (all splits)\n")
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


def _live_metrics(rows: list[dict]) -> dict:
    """TASK_ROUTES_ENABLED: did the router flag a live-info need where the corpus says SEARCH/WEATHER?"""
    tp = sum(r["live_expected"] and r["live_actual"] for r in rows)
    fp = sum(r["live_actual"] and not r["live_expected"] for r in rows)
    fn = sum(r["live_expected"] and not r["live_actual"] for r in rows)
    return {"precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None, "fp": fp, "fn": fn}


def _metrics(results: list[dict]) -> dict:
    """Accuracy, per-route P/R/F1, stability metrics and calibration for one slice."""
    total = len(results)
    correct = sum(1 for r in results if r["correct"])

    per_route: dict[str, dict] = {}
    for route in sorted(set(r["expected_route"] for r in results)):
        tp = sum(1 for r in results if r["expected_route"] == route and r["actual_route"] == route)
        fp = sum(1 for r in results if r["expected_route"] != route and r["actual_route"] == route)
        fn = sum(1 for r in results if r["expected_route"] == route and r["actual_route"] != route)
        precision = tp / (tp + fp) if (tp + fp) else 0
        recall = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
        per_route[route] = {
            "precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
            "support": tp + fn,
        }

    # Accuracy by the band the router *assigned* (what confidence claims vs. delivers)
    per_actual_band: dict[str, dict] = {}
    for band in ("LOCK", "HIGH", "MEDIUM", "LOW"):
        rows = [r for r in results if r["actual_band"] == band]
        if rows:
            per_actual_band[band] = {
                "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3), "count": len(rows),
            }

    # Reliability table: accuracy per confidence bin (locks excluded — always 1.0)
    calibration = []
    scored = [r for r in results if r["actual_band"] != "LOCK"]
    for lo in (0.0, 0.2, 0.4, 0.6, 0.8):
        rows = [r for r in scored if lo <= r["confidence"] < lo + 0.2 or (lo == 0.8 and r["confidence"] >= 1.0)]
        if rows:
            calibration.append({
                "bin": f"{lo:.1f}-{lo + 0.2:.1f}", "count": len(rows),
                "mean_conf": round(sum(r["confidence"] for r in rows) / len(rows), 3),
                "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 3),
            })
    ece = sum(abs(b["accuracy"] - b["mean_conf"]) * b["count"] for b in calibration) / len(scored) if scored else 0.0

    high_band = [r for r in results if r["actual_band"] == "HIGH"]
    general_predictions = [r for r in results if r["actual_route"] == "GENERAL"]
    stability_metrics = {
        "precision_at_confident": round(sum(r["correct"] for r in high_band) / len(high_band), 4) if high_band else 0.0,
        "recall_per_route": {
            route: m["recall"] for route, m in per_route.items() if route != "GENERAL"
        },
        "general_fpr": round(
            sum(1 for r in general_predictions if r["expected_route"] != "GENERAL") / len(general_predictions), 4
        ) if general_predictions else 0.0,
        "high_band_coverage": round(len(high_band) / total, 4) if total else 0.0,
    }

    unsure = [r for r in results if r["actual_band"] in ("MEDIUM", "LOW")]

    return {
        "overall": {"accuracy": round(correct / total, 4) if total else 0, "correct": correct, "total": total},
        "unsure": {"accuracy": round(sum(r["correct"] for r in unsure) / len(unsure), 4) if unsure else None,
                   "count": len(unsure)},
        "per_route": per_route,
        "per_actual_band": per_actual_band,
        "calibration": {"bins": calibration, "ece": round(ece, 4)},
        "stability_metrics": stability_metrics,
    }


@pytest.mark.asyncio
async def test_routing_accuracy(corpus: list[dict]) -> None:
    REPORTS_DIR.mkdir(exist_ok=True)
    leaks = find_leaks(corpus, load_prototypes())
    splits = assign_splits(corpus, leaks)
    results: list[dict] = []

    task_routes = settings.TASK_ROUTES_ENABLED
    for entry in corpus:
        body = _build_body(entry)
        plan = await classify(body)
        gold = fold_route(entry["route"])[0] if task_routes else entry["route"]
        results.append({
            "id": entry["id"],
            "split": splits[entry["id"]],
            "real": is_real(entry),
            "query": entry["query"][:80],
            "expected_route": gold,
            "actual_route": plan.route,
            "live_expected": entry["route"] in LIVE_ROUTES,
            "live_actual": getattr(plan, "live", None) is not None,
            "expected_band": entry.get("band"),
            "actual_band": plan.confidence_band,
            "confidence": plan.confidence,
            "correct": plan.route == gold,
        })

    all_metrics = _metrics(results)

    # Legacy: accuracy by the band the corpus *expects* (kept for baseline comparison)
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

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M"),
        "corpus_size": len(results),
        "config": {
            "semantic_v2": settings.SEMANTIC_V2_ENABLED,
            "learned": settings.LEARNED_ROUTER_ENABLED,
            "reranker": settings.RERANKER_ENABLED,
            "llm_classifier": settings.LLM_CLASSIFIER_ENABLED,
            "task_routes": task_routes,
        },
        "live": {s: _live_metrics([r for r in results if r["split"] == s]) for s in SPLITS} if task_routes else None,
        "leakage": {"count": len(leaks), "exact": sum(v == "exact" for v in leaks.values())},
        **all_metrics,
        "per_band": per_band,
        "splits": {s: _metrics([r for r in results if r["split"] == s]) for s in SPLITS},
        "real": {
            "count": sum(r["real"] for r in results),
            "all": _metrics([r for r in results if r["real"]]),
            "splits": {s: _metrics([r for r in results if r["real"] and r["split"] == s]) for s in SPLITS},
            "misroutes": [
                {"id": r["id"], "split": r["split"], "query": r["query"], "expected": r["expected_route"],
                 "actual": r["actual_route"], "confidence": r["confidence"]}
                for r in results if r["real"] and not r["correct"]
            ],
        },
        "confusion": confusion,
        "grids": {
            name: confusion_grid(rows, "expected_route", "actual_route")
            for name, rows in (("test", [r for r in results if r["split"] == "test"]),
                               ("real-test", [r for r in results if r["real"] and r["split"] == "test"]))
            if rows
        },
        "misroutes": [
            {
                "id": r["id"],
                "split": r["split"],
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
