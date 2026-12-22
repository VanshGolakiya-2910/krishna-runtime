"""Learned router — calibrated multinomial logistic regression over router/features.py.

Trained offline by `devtools.train_router` (scikit-learn, dev-only); served here with numpy
only. The model file holds weights with feature scaling folded in, the calibration
temperature, the band thresholds chosen on the dev split, and training metadata.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .features import FEATURE_DIM, ROUTES

log = logging.getLogger("krishna.router.learned")

_model: dict | None = None


def load(path: str | Path) -> bool:
    global _model
    path = Path(path)
    if not path.is_file():
        log.warning("learned router: model file not found at %s", path)
        return False
    data = np.load(path, allow_pickle=False)
    meta = json.loads(str(data["meta"]))
    if tuple(meta["routes"]) != ROUTES or int(meta["feature_dim"]) != FEATURE_DIM:
        log.error("learned router: %s was trained for a different feature layout — retrain it", path)
        return False
    _model = {
        "W": data["W"].astype(np.float32),
        "b": data["b"].astype(np.float32),
        "temperature": float(meta["temperature"]),
        "high": float(meta["thresholds"]["high"]),
        "medium": float(meta["thresholds"]["medium"]),
        "meta": meta,
    }
    log.info("learned router: loaded %s (trained %s, dev acc %.3f)",
             path.name, meta.get("trained_at"), meta.get("metrics", {}).get("dev_accuracy", 0))
    return True


def is_available() -> bool:
    return _model is not None


def reset() -> None:
    global _model
    _model = None


def predict(vec: np.ndarray) -> dict[str, float]:
    assert _model is not None
    logits = (_model["W"] @ vec + _model["b"]) / _model["temperature"]
    logits -= logits.max()
    p = np.exp(logits)
    p /= p.sum()
    return {route: round(float(prob), 4) for route, prob in zip(ROUTES, p)}


def decide(probs: dict[str, float]) -> tuple[str, float, str]:
    """(route, confidence, band). Below the MEDIUM threshold we fall back to GENERAL:
    a wrong specialist is worse than a capable generalist."""
    assert _model is not None
    route = max(probs, key=probs.get)
    conf = probs[route]
    if conf >= _model["high"]:
        return route, conf, "HIGH"
    if conf >= _model["medium"]:
        return route, conf, "MEDIUM"
    return "GENERAL", conf, "LOW"
