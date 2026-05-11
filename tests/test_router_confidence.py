from __future__ import annotations

from router.confidence import compute_confidence
from router.trace import RouteTrace


def test_compute_confidence_returns_high_at_threshold():
    # intent=0.8*0.35=0.28, domain=0.333*0.15=0.05 → 0.33 (below 0.40)
    # Add structure to push above HIGH threshold
    route, score, band = compute_confidence(
        intent_scores={"SEARCH": 0.8, "GENERAL": 0.0},
        structure_scores={"SEARCH": 0.5, "GENERAL": 0.0},
        domain_scores={"SEARCH": 0.333, "GENERAL": 0.0},
        context_scores={"SEARCH": 0.0, "GENERAL": 0.0},
        conflict_penalties={"SEARCH": 0.0, "GENERAL": 0.0},
        lock_route=None,
        confidence_high=0.40,
        confidence_medium=0.20,
        trace=RouteTrace(),
    )

    assert route == "SEARCH"
    assert band == "HIGH"
    assert score >= 0.4


def test_compute_confidence_returns_medium_between_thresholds():
    # intent=0.5*0.35=0.175, domain=0.333*0.15=0.05 → ~0.225 (MEDIUM)
    route, score, band = compute_confidence(
        intent_scores={"SEARCH": 0.5, "GENERAL": 0.0},
        structure_scores={"SEARCH": 0.0, "GENERAL": 0.0},
        domain_scores={"SEARCH": 0.333, "GENERAL": 0.0},
        context_scores={"SEARCH": 0.0, "GENERAL": 0.0},
        conflict_penalties={"SEARCH": 0.0, "GENERAL": 0.0},
        lock_route=None,
        confidence_high=0.40,
        confidence_medium=0.20,
        trace=RouteTrace(),
    )

    assert route == "SEARCH"
    assert band == "MEDIUM"
    assert 0.2 <= score < 0.4


def test_compute_confidence_falls_back_to_general_when_too_low():
    route, score, band = compute_confidence(
        intent_scores={"SEARCH": 0.1, "GENERAL": 0.0},
        structure_scores={"SEARCH": 0.0, "GENERAL": 0.0},
        domain_scores={"SEARCH": 0.0, "GENERAL": 0.0},
        context_scores={"SEARCH": 0.0, "GENERAL": 0.0},
        conflict_penalties={"SEARCH": 0.0, "GENERAL": 0.0},
        lock_route=None,
        confidence_high=0.40,
        confidence_medium=0.20,
        trace=RouteTrace(),
    )

    assert route == "GENERAL"
    assert band == "LOW"


def test_compute_confidence_lock_bypasses_all_other_scoring():
    route, score, band = compute_confidence(
        intent_scores={"SEARCH": 0.0, "GENERAL": 0.0},
        structure_scores={"SEARCH": 0.0, "GENERAL": 0.0},
        domain_scores={"SEARCH": 0.0, "GENERAL": 0.0},
        context_scores={"SEARCH": 0.0, "GENERAL": 0.0},
        conflict_penalties={"SEARCH": 1.0, "GENERAL": 0.0},
        lock_route="CODING",
        confidence_high=0.40,
        confidence_medium=0.20,
        trace=RouteTrace(),
    )

    assert (route, score, band) == ("CODING", 1.0, "LOCK")
