from __future__ import annotations

from router.conflicts import compute_conflicts
from router.trace import RouteTrace


def test_compute_conflicts_applies_dominant_route_suppression():
    penalties = compute_conflicts(
        {"CREATIVE": 1.0, "CODING": 0.8, "WEATHER": 0.2, "GENERAL": 0.0},
        RouteTrace(),
        {"CREATIVE": 2.0, "CODING": 1.0, "WEATHER": 0.2, "GENERAL": 0.0},
    )

    assert penalties["CODING"] > 0
    assert penalties.get("WEATHER", 0.0) == 0.0


def test_compute_conflicts_respects_minimum_dominance_threshold():
    penalties = compute_conflicts(
        {"CREATIVE": 0.1, "CODING": 0.09, "GENERAL": 0.0},
        RouteTrace(),
        {"CREATIVE": 0.1, "CODING": 0.09, "GENERAL": 0.0},
    )

    assert all(value == 0.0 for value in penalties.values())

