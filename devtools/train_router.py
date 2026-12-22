"""Train the learned router (router/learned.py) from the eval corpus + prototypes.

    uv run python -m devtools.train_router                 # train, report, write config/router_model.npz
    uv run python -m devtools.train_router --dry-run       # report only

Data discipline (see devtools/eval_data.py):
  train split + prototype phrases → fit weights
  dev split                       → choose C, fit calibration temperature, choose band thresholds
  test split                      → reported only, never used for any decision
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime

import numpy as np

from devtools.eval_data import REPO_ROOT, assign_splits, entry_body, find_leaks, load_corpus, load_prototypes

MODEL_PATH = REPO_ROOT / "config" / "router_model.npz"
C_GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
T_GRID = np.round(np.arange(0.3, 4.01, 0.05), 2)
HIGH_PRECISION_TARGET = 0.97     # HIGH band must be at least this precise on dev
MEDIUM_PRECISION_TARGET = 0.85   # below this, falling back to GENERAL is the better bet


def _softmax(logits: np.ndarray) -> np.ndarray:
    logits = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def _ece(probs: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = probs.max(axis=1), probs.argmax(axis=1)
    ece = 0.0
    for lo in np.linspace(0, 1, bins, endpoint=False):
        m = (conf >= lo) & (conf < lo + 1 / bins)
        if m.any():
            ece += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(ece)


def _threshold_for(probs: np.ndarray, y: np.ndarray, target: float) -> float:
    """Lowest confidence threshold whose accepted predictions are ≥ target precise."""
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y
    for t in np.round(np.arange(0.30, 0.96, 0.01), 2):
        m = conf >= t
        if m.sum() >= 10 and correct[m].mean() >= target:
            return float(t)
    return 0.95


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="don't write the model file")
    args = ap.parse_args(argv)

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    from router import embeddings
    from router.features import FEATURE_DIM, ROUTES, features_for_body

    if not embeddings.init():
        print("✗ fastembed unavailable")
        return 1
    protos = load_prototypes()
    embeddings.build_prototype_centroids(protos)

    corpus = load_corpus()
    splits = assign_splits(corpus, find_leaks(corpus, protos))

    def featurize(bodies_labels):
        X, y = [], []
        for body, route in bodies_labels:
            vec, _ = features_for_body(body, protos)
            if vec is not None:
                X.append(vec)
                y.append(ROUTES.index(route))
        return np.array(X), np.array(y)

    rows = {s: [(entry_body(e), e["route"]) for e in corpus if splits[e["id"]] == s and e["query"]]
            for s in ("train", "dev", "test")}
    rows["train"] += [({"messages": [{"role": "user", "content": p}]}, route)
                      for route, phrases in protos.items() for p in phrases]
    data = {s: featurize(r) for s, r in rows.items()}
    (Xtr, ytr), (Xdv, ydv), (Xte, yte) = data["train"], data["dev"], data["test"]
    print(f"features={FEATURE_DIM}  train={len(ytr)} (incl. prototypes)  dev={len(ydv)}  test={len(yte)}")

    scaler = StandardScaler().fit(Xtr)
    best = None
    for C in C_GRID:
        for cw in (None, "balanced"):
            clf = LogisticRegression(C=C, class_weight=cw, max_iter=5000).fit(scaler.transform(Xtr), ytr)
            acc = (clf.predict(scaler.transform(Xdv)) == ydv).mean()
            print(f"  C={C:<5} class_weight={str(cw):<9} dev_acc={acc:.3f}")
            if best is None or acc > best[0]:
                best = (acc, C, cw, clf)
    dev_acc, C, cw, clf = best

    # Fold the scaler into the weights: W·((x-μ)/σ)+b == (W/σ)·x + (b - W·μ/σ)
    W = (clf.coef_ / scaler.scale_).astype(np.float32)
    b = (clf.intercept_ - clf.coef_ @ (scaler.mean_ / scaler.scale_)).astype(np.float32)

    def probs(X, T=1.0):
        return _softmax((X @ W.T + b) / T)

    nll = [(-np.log(probs(Xdv, T)[np.arange(len(ydv)), ydv] + 1e-12).mean(), T) for T in T_GRID]
    T = float(min(nll)[1])
    p_dev, p_test = probs(Xdv, T), probs(Xte, T)
    high = _threshold_for(p_dev, ydv, HIGH_PRECISION_TARGET)
    medium = min(_threshold_for(p_dev, ydv, MEDIUM_PRECISION_TARGET), high)

    test_pred = p_test.argmax(axis=1)
    test_acc = float((test_pred == yte).mean())
    recall = {r: round(float((test_pred[yte == i] == i).mean()), 3) for i, r in enumerate(ROUTES) if (yte == i).any()}

    def band_report(p, y):
        conf, ok = p.max(axis=1), p.argmax(axis=1) == y
        out = {}
        for name, m in (("HIGH", conf >= high), ("MEDIUM", (conf >= medium) & (conf < high)), ("LOW", conf < medium)):
            out[name] = {"count": int(m.sum()), "accuracy": round(float(ok[m].mean()), 3) if m.any() else None}
        return out

    metrics = {
        "dev_accuracy": round(float(dev_acc), 4),
        "test_accuracy": round(test_acc, 4),
        "dev_ece_uncalibrated": round(_ece(probs(Xdv), ydv), 4),
        "dev_ece": round(_ece(p_dev, ydv), 4),
        "test_ece": round(_ece(p_test, yte), 4),
        "test_recall": recall,
        "test_bands": band_report(p_test, yte),
    }
    print(f"\nchosen C={C} class_weight={cw}  temperature={T}  thresholds high={high} medium={medium}")
    print(json.dumps(metrics, indent=2))
    print("note: test accuracy here = argmax, before the LOW→GENERAL fallback. The eval harness measures the full router.")

    if args.dry_run:
        return 0
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=REPO_ROOT).stdout.strip()
    except OSError:
        commit = ""
    meta = {
        "routes": list(ROUTES), "feature_dim": FEATURE_DIM, "embedding_model": "BAAI/bge-small-en-v1.5",
        "temperature": T, "thresholds": {"high": high, "medium": medium},
        "C": C, "class_weight": cw, "trained_at": datetime.now().isoformat(timespec="seconds"),
        "git_commit": commit, "corpus_size": len(corpus),
        "n_train": int(len(ytr)), "n_dev": int(len(ydv)), "n_test": int(len(yte)), "metrics": metrics,
    }
    np.savez_compressed(MODEL_PATH, W=W, b=b, meta=np.array(json.dumps(meta)))
    print(f"\n→ {MODEL_PATH.relative_to(REPO_ROOT)} ({MODEL_PATH.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
