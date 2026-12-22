"""Learned router: model loading, banding, and train/serve feature parity."""
from __future__ import annotations

import json

import numpy as np
import pytest

from router import learned
from router.features import FEATURE_DIM, ROUTES


@pytest.fixture(autouse=True)
def _reset():
    learned.reset()
    yield
    learned.reset()


def _write_model(path, *, routes=ROUTES, dim=FEATURE_DIM, high=0.7, medium=0.4, W=None):
    W = W if W is not None else np.zeros((len(routes), dim), dtype=np.float32)
    meta = {"routes": list(routes), "feature_dim": dim, "temperature": 1.0,
            "thresholds": {"high": high, "medium": medium}}
    np.savez(path, W=W, b=np.zeros(len(routes), dtype=np.float32), meta=np.array(json.dumps(meta)))
    return path


def test_missing_model_file_is_not_fatal(tmp_path):
    assert learned.load(tmp_path / "nope.npz") is False
    assert not learned.is_available()


def test_rejects_model_trained_for_different_features(tmp_path):
    assert learned.load(_write_model(tmp_path / "m.npz", dim=FEATURE_DIM - 1)) is False
    assert learned.load(_write_model(tmp_path / "m.npz", routes=ROUTES[::-1])) is False


def test_predict_is_a_distribution(tmp_path):
    W = np.zeros((len(ROUTES), FEATURE_DIM), dtype=np.float32)
    W[ROUTES.index("CODING"), 0] = 5.0
    assert learned.load(_write_model(tmp_path / "m.npz", W=W))
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    vec[0] = 1.0
    probs = learned.predict(vec)
    assert set(probs) == set(ROUTES)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-3)
    assert max(probs, key=probs.get) == "CODING"


@pytest.mark.parametrize("probs,expected", [
    ({"CODING": 0.9, "GENERAL": 0.1}, ("CODING", 0.9, "HIGH")),
    ({"CODING": 0.5, "GENERAL": 0.5}, ("CODING", 0.5, "MEDIUM")),
    ({"CODING": 0.3, "MATH": 0.3, "GENERAL": 0.2}, ("GENERAL", 0.3, "LOW")),   # unsure → generalist
])
def test_decide_bands(tmp_path, probs, expected):
    assert learned.load(_write_model(tmp_path / "m.npz", high=0.7, medium=0.4))
    assert learned.decide(probs) == expected


def test_shipped_model_loads():
    """config/router_model.npz must match the current feature layout — retrain if this fails."""
    assert learned.load("config/router_model.npz")


@pytest.mark.asyncio
async def test_train_serve_feature_parity(monkeypatch):
    """classify() must score exactly the features the trainer saw."""
    from router import embeddings
    if not embeddings.init():
        pytest.skip("fastembed model unavailable")
    from config.settings import settings
    from router.features import features_for_body
    from router.router import _ensure_prototypes, classify

    monkeypatch.setattr(settings, "LEARNED_ROUTER_ENABLED", True)
    monkeypatch.setattr(settings, "RERANKER_ENABLED", False)
    monkeypatch.setattr(settings, "SHADOW_ROUTER_ENABLED", False)
    assert learned.load("config/router_model.npz")
    protos = _ensure_prototypes()
    embeddings.build_prototype_centroids(protos)

    bodies = [
        {"messages": [{"role": "user", "content": "write a python function that reverses a linked list"}]},
        {"messages": [{"role": "user", "content": "is it better to rent or buy if I might move in 3 years"}]},
        {"messages": [{"role": "user", "content": "will it rain in mumbai tomorrow"}]},
        {"messages": [
            {"role": "user", "content": "fix this sql query for me"},
            {"role": "assistant", "content": "Sure, paste it."},
            {"role": "user", "content": "also make it faster"},
        ]},
    ]
    for body in bodies:
        plan = await classify(body)
        assert plan.method == "learned"
        vec, _ = features_for_body(body, protos, context_window=settings.CONTEXT_WINDOW_SIZE)
        expected = learned.predict(vec)
        served = plan._trace_dict["learned"]["scores"]
        assert served == expected, body["messages"][-1]["content"]
