from __future__ import annotations

import sys
import types

import router.semantic as semantic


def test_warmup_returns_false_when_model_load_fails(monkeypatch):
    class FakeNumpy:
        @staticmethod
        def mean(values, axis=0):
            return values[0]

    class BrokenTextEmbedding:
        def __init__(self, model_name):
            raise FileNotFoundError("missing model.onnx")

    fake_fastembed = types.SimpleNamespace(TextEmbedding=BrokenTextEmbedding)

    monkeypatch.setitem(sys.modules, "numpy", FakeNumpy)
    monkeypatch.setitem(sys.modules, "fastembed", fake_fastembed)
    monkeypatch.setattr(semantic, "_model", None)
    monkeypatch.setattr(semantic, "_proto_embeddings", {})
    monkeypatch.setattr(semantic, "_np", None)

    assert semantic.warmup() is False
    assert semantic._model is None
    assert semantic._proto_embeddings == {}
