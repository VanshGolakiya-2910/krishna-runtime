"""Fine-tuned two-head router (phase 5): task × live-info need, conversation-aware.

A small encoder (bge-small, fine-tuned by devtools/train_finetuned.py) reads the latest user
message plus the previous turn and predicts
    task: GENERAL | CODING | MATH | CREATIVE | REASONING
    live: none | web | weather
Served with onnxruntime + tokenizers (both already runtime deps via fastembed) — no torch.

Model directory (FINETUNED_ROUTER_PATH):
    model.onnx       inputs input_ids, attention_mask, token_type_ids → task_logits, live_logits
    tokenizer.json
    meta.json        labels, max_len, temperature, band thresholds, live threshold, metrics
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("krishna.router.finetuned")

TASKS = ("GENERAL", "CODING", "MATH", "CREATIVE", "REASONING")
LIVE = ("none", "web", "weather")
CONTEXT_CHARS = 300

_model: dict | None = None


def _text(content) -> str:
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content or "")


def split_messages(messages: list[dict]) -> tuple[str, list[dict]]:
    """(latest user message, earlier user/assistant turns) from a chat body's messages."""
    msgs = [{"role": m.get("role"), "content": _text(m.get("content")).strip()}
            for m in messages or [] if m.get("role") in ("user", "assistant")]
    msgs = [m for m in msgs if m["content"]]
    if msgs and msgs[-1]["role"] == "user":
        return msgs[-1]["content"], msgs[:-1]
    return "", msgs


def context_text(history: list[dict]) -> str:
    """The second input segment: the previous user turn and the reply to it. Shared by
    training and serving so both see exactly the same text."""
    if not history:
        return ""
    last_user = next((m["content"] for m in reversed(history) if m["role"] == "user"), "")
    last_reply = history[-1]["content"] if history[-1]["role"] == "assistant" else ""
    parts = []
    if last_user:
        parts.append("previous: " + last_user[:CONTEXT_CHARS])
    if last_reply:
        parts.append("reply: " + last_reply[:CONTEXT_CHARS])
    return " | ".join(parts)


def encode(tokenizer, queries: list[str], contexts: list[str], max_len: int) -> dict[str, np.ndarray]:
    """Batch-encode (query, context) pairs, padded to the longest. Used by training too."""
    tokenizer.enable_truncation(max_length=max_len)
    tokenizer.no_padding()
    encs = [tokenizer.encode(q, c) if c else tokenizer.encode(q) for q, c in zip(queries, contexts)]
    n = max(len(e.ids) for e in encs)
    ids = np.zeros((len(encs), n), dtype=np.int64)
    mask = np.zeros_like(ids)
    types = np.zeros_like(ids)
    for i, e in enumerate(encs):
        ids[i, :len(e.ids)] = e.ids
        mask[i, :len(e.ids)] = e.attention_mask
        types[i, :len(e.ids)] = e.type_ids
    return {"input_ids": ids, "attention_mask": mask, "token_type_ids": types}


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def load(path: str | Path) -> bool:
    global _model
    path = Path(path)
    try:
        import onnxruntime as ort
        from tokenizers import Tokenizer
        meta = json.loads((path / "meta.json").read_text())
        if tuple(meta["tasks"]) != TASKS or tuple(meta["live"]) != LIVE:
            log.error("finetuned router: %s has different labels — retrain it", path)
            return False
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = int(meta.get("threads", 2))
        session = ort.InferenceSession(str(path / meta.get("onnx", "model.onnx")), opts,
                                       providers=["CPUExecutionProvider"])
        tok = Tokenizer.from_file(str(path / "tokenizer.json"))
    except (OSError, ValueError, KeyError, ImportError) as e:
        log.warning("finetuned router: not loaded from %s (%s)", path, e)
        return False
    except Exception as e:                 # onnxruntime raises its own exception types
        log.warning("finetuned router: not loaded from %s (%s: %s)", path, type(e).__name__, e)
        return False
    inputs = {i.name for i in session.get_inputs()}
    _model = {"session": session, "tokenizer": tok, "meta": meta, "inputs": inputs}
    log.info("finetuned router: loaded %s (trained %s, dev task acc %.3f)", path.name,
             meta.get("trained_at"), meta.get("metrics", {}).get("dev", {}).get("task_accuracy", 0))
    return True


def is_available() -> bool:
    return _model is not None


def reset() -> None:
    global _model
    _model = None


def predict_batch(queries: list[str], contexts: list[str]) -> list[dict]:
    """→ [{task_probs, live_probs}] (task temperature-calibrated)."""
    assert _model is not None
    m = _model["meta"]
    feed = encode(_model["tokenizer"], queries, contexts, int(m["max_len"]))
    feed = {k: v for k, v in feed.items() if k in _model["inputs"]}
    task_logits, live_logits = _model["session"].run(None, feed)
    tp = _softmax(task_logits / float(m["temperature"]))
    lp = _softmax(live_logits)
    return [{"task_probs": dict(zip(TASKS, map(float, t))), "live_probs": dict(zip(LIVE, map(float, l)))}
            for t, l in zip(tp, lp)]


def predict_body(body: dict) -> dict:
    query, history = split_messages(body.get("messages") or [])
    return predict_batch([query], [context_text(history)])[0]


def decide(pred: dict) -> tuple[str, float, str, str | None, float]:
    """(task, confidence, band, live kind or None, live probability). Below the MEDIUM
    threshold the task falls back to GENERAL, as with the learned router."""
    assert _model is not None
    m = _model["meta"]
    tp, lp = pred["task_probs"], pred["live_probs"]
    task = max(tp, key=tp.get)
    conf = tp[task]
    if conf >= m["thresholds"]["high"]:
        band = "HIGH"
    elif conf >= m["thresholds"]["medium"]:
        band = "MEDIUM"
    else:
        task, band = "GENERAL", "LOW"
    live_p = 1.0 - lp["none"]
    live = (max(("web", "weather"), key=lambda k: lp[k]) if live_p >= m["live_threshold"] else None)
    return task, round(conf, 4), band, live, round(live_p, 4)
