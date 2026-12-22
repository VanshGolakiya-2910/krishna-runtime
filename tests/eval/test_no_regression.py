"""
Krishna Runtime — regression gate (stability metrics)
Gates on the held-out TEST split (see devtools/eval_data.py) — train/dev may be tuned on.
Gates on four metrics that remain stable as the adversarial corpus grows:
  1. precision_at_confident — when HIGH band, how often correct?
  2. recall_per_route       — per non-GENERAL route, what fraction routed correctly?
  3. general_fpr            — of GENERAL predictions, what fraction are wrong?
  4. high_band_coverage     — what fraction of queries reach HIGH band?
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPORTS_DIR = Path(__file__).parent / "reports"

MIN_PRECISION_AT_CONFIDENT = 0.82
MIN_RECALL_PER_ROUTE = 0.60
MAX_GENERAL_FPR = 0.30
MIN_HIGH_BAND_COVERAGE = 0.45


def test_stability_gates() -> None:
    report_path = REPORTS_DIR / "latest.json"
    if not report_path.exists():
        pytest.skip("No eval report — run test_routing_accuracy first")

    latest = json.loads(report_path.read_text())
    sm = latest.get("splits", {}).get("test", {}).get("stability_metrics")
    if not sm:
        pytest.skip("Report missing stability_metrics — re-run eval")

    assert sm["precision_at_confident"] >= MIN_PRECISION_AT_CONFIDENT, (
        f"Precision@Confident dropped: {sm['precision_at_confident']:.3f} "
        f"< {MIN_PRECISION_AT_CONFIDENT} — HIGH-band predictions are unreliable"
    )

    for route, recall in sm.get("recall_per_route", {}).items():
        assert recall >= MIN_RECALL_PER_ROUTE, (
            f"{route} recall collapsed: {recall:.3f} < {MIN_RECALL_PER_ROUTE} "
            f"— too many {route} queries falling to GENERAL"
        )

    assert sm["general_fpr"] <= MAX_GENERAL_FPR, (
        f"GENERAL false-positive rate too high: {sm['general_fpr']:.3f} "
        f"> {MAX_GENERAL_FPR} — GENERAL is absorbing non-GENERAL queries"
    )

    assert sm["high_band_coverage"] >= MIN_HIGH_BAND_COVERAGE, (
        f"HIGH-band coverage too low: {sm['high_band_coverage']:.3f} "
        f"< {MIN_HIGH_BAND_COVERAGE} — router not confident enough"
    )
