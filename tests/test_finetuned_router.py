"""router/finetuned.py: input construction (shared by training and serving) and decisions.
No trained model needed; a model-backed parity check runs only if models/router-ft exists."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from router import finetuned as ft

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "router-ft"


def test_split_messages_and_context():
    msgs = [
        {"role": "system", "content": "be nice"},
        {"role": "user", "content": "how do I undo my last commit?"},
        {"role": "assistant", "content": "git reset --soft HEAD~1"},
        {"role": "user", "content": [{"type": "text", "text": "and if it's pushed?"}]},
    ]
    q, hist = ft.split_messages(msgs)
    assert q == "and if it's pushed?" and [m["role"] for m in hist] == ["user", "assistant"]
    assert ft.context_text(hist) == "previous: how do I undo my last commit? | reply: git reset --soft HEAD~1"
    assert ft.context_text([]) == ""
    assert len(ft.context_text([{"role": "user", "content": "x" * 999}, {"role": "assistant", "content": "y"}])) < 700


def test_split_messages_without_trailing_user():
    q, hist = ft.split_messages([{"role": "assistant", "content": "hi"}])
    assert q == "" and len(hist) == 1


def _tiny_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "and": 4, "tomorrow": 5, "weather": 6, "in": 7, "pune": 8}
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    return tok


def test_encode_pads_and_marks_segments():
    enc = ft.encode(_tiny_tokenizer(), ["and tomorrow", "weather in pune today"], ["weather in pune", ""], 64)
    assert enc["input_ids"].shape == enc["attention_mask"].shape == enc["token_type_ids"].shape
    assert enc["input_ids"].dtype == np.int64
    assert enc["token_type_ids"][0].max() == 1 and enc["token_type_ids"][1].max() == 0      # pair vs single
    assert enc["attention_mask"][0].sum() == 8 and enc["attention_mask"][1].sum() == 6
    enc = ft.encode(_tiny_tokenizer(), ["weather in pune " * 50], [""], 16)
    assert enc["input_ids"].shape[1] == 16                                                  # truncated


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(ft, "_model", {"meta": {"thresholds": {"high": 0.8, "medium": 0.5}, "live_threshold": 0.4}})


def _pred(task: dict, live: dict) -> dict:
    tp = {t: 0.0 for t in ft.TASKS} | task
    return {"task_probs": tp, "live_probs": {"none": 1.0, "web": 0.0, "weather": 0.0} | live}


@pytest.mark.parametrize("pred,expected", [
    (_pred({"CODING": 0.9, "GENERAL": 0.1}, {}), ("CODING", "HIGH", None)),
    (_pred({"MATH": 0.6, "GENERAL": 0.4}, {"none": 0.5, "web": 0.45, "weather": 0.05}), ("MATH", "MEDIUM", "web")),
    (_pred({"CREATIVE": 0.4, "REASONING": 0.35, "GENERAL": 0.25}, {}), ("GENERAL", "LOW", None)),   # LOW → GENERAL
    (_pred({"GENERAL": 0.95, "MATH": 0.05}, {"none": 0.2, "web": 0.1, "weather": 0.7}), ("GENERAL", "HIGH", "weather")),
])
def test_decide(fake_model, pred, expected):
    task, conf, band, live, live_p = ft.decide(pred)
    assert (task, band, live) == expected
    assert live_p == pytest.approx(1 - pred["live_probs"]["none"])


@pytest.mark.skipif(not (MODEL_DIR / "meta.json").exists(), reason="no trained model in models/router-ft")
def test_trained_model_loads_and_predicts():
    assert ft.load(MODEL_DIR)
    try:
        pred = ft.predict_body({"messages": [{"role": "user", "content": "weather in pune tomorrow"}]})
        assert abs(sum(pred["task_probs"].values()) - 1) < 1e-4 and abs(sum(pred["live_probs"].values()) - 1) < 1e-4
        assert ft.decide(pred)[3] == "weather"
    finally:
        ft.reset()


def test_live_threshold_prefers_recall_within_range():
    from devtools.train_finetuned import LIVE_THRESHOLD_RANGE, live_balanced_recall, live_threshold_for
    gold = np.array([True] * 10 + [False] * 30)
    # live needs score 0.3–0.95; two "none" items score 0.5 → a higher threshold is more precise but misses some
    live_p = np.concatenate([np.linspace(0.3, 0.95, 10), np.full(28, 0.05), [0.5, 0.5]])
    t = live_threshold_for(live_p, gold)
    assert LIVE_THRESHOLD_RANGE[0] <= t <= LIVE_THRESHOLD_RANGE[1]
    assert t <= 0.3                                   # keeps all 10 live needs at precision 10/12 ≥ floor
    assert live_threshold_for(np.full(5, 0.99), np.zeros(5, dtype=bool)) == 0.4   # no positives → default
    assert live_balanced_recall(np.array([0, 0, 1, 2]), np.array([0, 1, 1, 2])) == pytest.approx((1 + 0.5 + 1) / 3)
