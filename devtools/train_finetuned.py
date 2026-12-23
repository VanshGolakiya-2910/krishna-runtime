"""Fine-tune the two-head router (task × live need) and export it for CPU serving.

    uv sync --group train
    uv run python -m devtools.train_finetuned                 # → models/router-ft/
    uv run python -m devtools.train_finetuned --no-generated  # ablation: corpus + prototypes only
    uv run python -m devtools.train_finetuned --seeds 0,1,2   # seed variance + paired comparison
                                                              # vs the current router (bootstrap CI)

Data discipline (same as devtools/train_router.py):
  fit:      corpus train split + prototypes + data/router/ (generated, leakage-guarded)
  choose:   corpus dev split — best epoch, temperature, band thresholds, live threshold
  report:   corpus test split, slice probes, real (observed) dev/test — never used to decide

Model: bge-small encoder, CLS → dropout → task head (5) and live head (3); input is the
latest user message, paired with the previous turn (router/finetuned.context_text).
Exported to ONNX, dynamically quantised to int8, and evaluated through router/finetuned.py
so the reported numbers are what serving does.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from devtools.eval_data import REPO_ROOT, assign_splits, find_leaks, is_real, load_corpus, load_prototypes
from router import finetuned as ft

OUT_DIR = REPO_ROOT / "models" / "router-ft"
REPORT = REPO_ROOT / "tests" / "eval" / "reports" / "finetuned.md"
BASE = "BAAI/bge-small-en-v1.5"
HIGH_PRECISION_TARGET = 0.97
MEDIUM_PRECISION_TARGET = 0.85
LIVE_PRECISION_FLOOR = 0.75     # live threshold: best dev F2 (recall-weighted) above this precision
LIVE_THRESHOLD_RANGE = (0.20, 0.60)
LEGACY = {"SEARCH": ("GENERAL", "web"), "WEATHER": ("GENERAL", "weather")}


# ── data ─────────────────────────────────────────────────────────────────────
def labels_for(route: str) -> tuple[str, str]:
    return LEGACY.get(route, (route, "none"))


def row(query: str, history: list[dict] | None, task: str, live: str, rid: str, route: str) -> dict:
    return {"id": rid, "query": query, "context": ft.context_text(history or []), "history": history or [],
            "task": task, "live": live, "route": route}


def build_data(use_generated: bool, use_public: bool = True) -> dict[str, list[dict]]:
    from devtools.train_data import load_generated, load_probes, load_topic_change

    corpus, protos = load_corpus(), load_prototypes()
    splits = assign_splits(corpus, find_leaks(corpus, protos))
    data: dict[str, list[dict]] = {k: [] for k in ("train", "dev", "test", "probes", "topic-change", "real-dev", "real-test")}
    for e in corpus:
        if not e.get("query"):
            continue
        t, l = labels_for(e["route"])
        r = row(e["query"], e.get("history"), t, l, e["id"], e["route"])
        data[splits[e["id"]]].append(r)
        if is_real(e) and splits[e["id"]] in ("dev", "test"):
            data["real-" + splits[e["id"]]].append(r)
    for route, phrases in protos.items():
        t, l = labels_for(route)
        data["train"] += [row(p, None, t, l, f"proto-{route}-{i}", route) for i, p in enumerate(phrases)]
    if use_public:
        from devtools.public_data import load_public
        for g in load_public(guard=True):
            data["train"].append(row(g["query"], g["history"], g["task"], g["live"] or "none", g["id"], g["route"]))
    if use_generated:
        for g in load_generated(guard=True):
            data["train"].append(row(g["query"], g["history"], g["task"], g["live"] or "none", g["id"], g["route"]))
    for p in load_probes():
        t, l = labels_for(p["route"])
        data["probes"].append(row(p["query"], p.get("history"), t, l, p["id"], p["route"]))
    for p in load_topic_change():
        t, l = labels_for(p["route"])
        data["topic-change"].append(row(p["query"], p.get("history"), t, l, p["id"], p["route"]))
    return data


# ── metrics ──────────────────────────────────────────────────────────────────
def threshold_for(conf: np.ndarray, ok: np.ndarray, target: float) -> float:
    """Lowest confidence threshold whose accepted predictions are ≥ target precise (≥10 of them)."""
    for t in np.round(np.arange(0.30, 0.96, 0.01), 2):
        m = conf >= t
        if m.sum() >= 10 and ok[m].mean() >= target:
            return float(t)
    return 0.95


def live_threshold_for(live_p: np.ndarray, gold_live: np.ndarray) -> float:
    """Dev threshold with the best F2 (recall counts double) among those ≥ LIVE_PRECISION_FLOOR
    precise, searched within LIVE_THRESHOLD_RANGE. A missed live need gives a made-up answer, an
    extra one only costs a search, so recall comes first. The range keeps a small dev set (few
    live positives) from pushing the threshold to an extreme; ties go to the lower threshold."""
    lo, hi = LIVE_THRESHOLD_RANGE
    best_t, best_f = 0.4, -1.0
    for t in np.round(np.arange(lo, hi + 1e-9, 0.05), 2):
        m = live_p >= t
        tp = float((m & gold_live).sum())
        if not m.sum() or not gold_live.sum():
            continue
        prec, rec = tp / m.sum(), tp / gold_live.sum()
        if prec < LIVE_PRECISION_FLOOR or prec + rec == 0:
            continue
        f2 = 5 * prec * rec / (4 * prec + rec)
        if f2 > best_f + 1e-9:
            best_t, best_f = float(t), f2
    return best_t


def live_balanced_recall(pred: np.ndarray, gold: np.ndarray) -> float:
    """Mean recall over the live classes present in gold (none / web / weather)."""
    return float(np.mean([(pred[gold == c] == c).mean() for c in np.unique(gold)]))


def evaluate(rows: list[dict]) -> dict:
    """Metrics through the *serving* path (router/finetuned.py on the exported model)."""
    from devtools.error_analysis import slices_for

    if not rows:
        return {"n": 0}
    preds = []
    for i in range(0, len(rows), 64):
        chunk = rows[i:i + 64]
        preds += ft.predict_batch([r["query"] for r in chunk], [r["context"] for r in chunk])
    dec = [ft.decide(p) for p in preds]
    ok = np.array([d[0] == r["task"] for d, r in zip(dec, rows)])
    bands = np.array([d[2] for d in dec])
    gl = np.array([r["live"] != "none" for r in rows])
    pl = np.array([d[3] is not None for d in dec])
    kind_ok = np.array([(d[3] or "none") == r["live"] for d, r in zip(dec, rows)])
    hi = bands == "HIGH"
    unsure = ~hi
    out = {
        "n": len(rows),
        "task_accuracy": round(float(ok.mean()), 4),
        "high_precision": round(float(ok[hi].mean()), 4) if hi.any() else None,
        "high_coverage": round(float(hi.mean()), 4),
        "unsure_accuracy": round(float(ok[unsure].mean()), 4) if unsure.any() else None,
        "unsure_n": int(unsure.sum()),
        "live_precision": round(float(gl[pl].mean()), 4) if pl.any() else None,
        "live_recall": round(float(pl[gl].mean()), 4) if gl.any() else None,
        "live_kind_accuracy": round(float(kind_ok.mean()), 4),
        "both_right": round(float((ok & kind_ok).mean()), 4),
    }
    recall = {}
    for t in ft.TASKS:
        m = np.array([r["task"] == t for r in rows])
        if m.any():
            recall[t] = round(float(ok[m].mean()), 3)
    out["task_recall"] = recall
    sl: dict[str, list[bool]] = {}
    for r, good in zip(rows, ok):
        for s in slices_for({"query": r["query"], "route": r["route"], "history": r["history"]}):
            sl.setdefault(s, []).append(bool(good))
    out["slices"] = {s: {"n": len(v), "accuracy": round(sum(v) / len(v), 3)} for s, v in sl.items()}
    out["errors"] = [
        {"id": r["id"], "query": r["query"][:80], "context": bool(r["context"]), "gold": f"{r['task']}+{r['live']}",
         "pred": f"{d[0]}+{d[3] or 'none'}", "conf": d[1], "band": d[2]}
        for r, d, good, k in zip(rows, dec, ok, kind_ok) if not (good and k)
    ]
    return out


# ── training ─────────────────────────────────────────────────────────────────
def train(data: dict, args, seed: int, out: Path) -> Path:
    import torch
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from torch import nn
    from transformers import AutoModel

    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(args.threads)
    tok = Tokenizer.from_file(hf_hub_download(args.base, "tokenizer.json"))

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = AutoModel.from_pretrained(args.base)
            h = self.enc.config.hidden_size
            self.drop = nn.Dropout(0.1)
            self.task = nn.Linear(h, len(ft.TASKS))
            self.live = nn.Linear(h, len(ft.LIVE))

        def forward(self, input_ids, attention_mask, token_type_ids):
            cls = self.enc(input_ids=input_ids, attention_mask=attention_mask,
                           token_type_ids=token_type_ids).last_hidden_state[:, 0]
            cls = self.drop(cls)
            return self.task(cls), self.live(cls)

    net = Net()
    tr = data["train"][:args.limit] if args.limit else data["train"]
    y_task = {t: i for i, t in enumerate(ft.TASKS)}
    y_live = {l: i for i, l in enumerate(ft.LIVE)}

    def batch(rows):
        enc = ft.encode(tok, [r["query"] for r in rows], [r["context"] for r in rows], args.max_len)
        return {k: torch.from_numpy(v) for k, v in enc.items()}

    def logits(rows):
        net.eval()
        outs_t, outs_l = [], []
        with torch.no_grad():
            for i in range(0, len(rows), 64):
                t, l = net(**batch(rows[i:i + 64]))
                outs_t.append(t.numpy())
                outs_l.append(l.numpy())
        return np.concatenate(outs_t), np.concatenate(outs_l)

    steps = args.epochs * ((len(tr) + args.batch - 1) // args.batch)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    warm = max(1, int(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (steps - s) / max(1, steps - warm)))
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    live_counts = np.bincount([y_live[r["live"]] for r in tr], minlength=len(ft.LIVE))
    if args.live_balance:
        # sqrt inverse-frequency weights (mean 1): public prompts are ~97% "none", which taught the
        # live head that live needs are rare. sqrt, not full inverse, to avoid over-flagging.
        w = np.sqrt(live_counts.sum() / np.maximum(live_counts, 1))
        w = w / w.mean()
    else:
        w = np.ones(len(ft.LIVE))
    ce_live = nn.CrossEntropyLoss(weight=torch.tensor(w, dtype=torch.float32), label_smoothing=0.05)
    print(f"live counts {dict(zip(ft.LIVE, live_counts.tolist()))}  live weights {np.round(w, 2).tolist()}")
    dev = data["dev"]
    dev_t = np.array([y_task[r["task"]] for r in dev])
    dev_l = np.array([y_live[r["live"]] for r in dev])
    best, best_state = None, None
    print(f"train={len(tr)} dev={len(dev)} steps={steps} (epochs={args.epochs}, batch={args.batch}, lr={args.lr})")
    for epoch in range(args.epochs):
        net.train()
        order = list(range(len(tr)))
        random.shuffle(order)
        t0, total = time.time(), 0.0
        for i in range(0, len(order), args.batch):
            rows = [tr[j] for j in order[i:i + args.batch]]
            b = batch(rows)
            lt, ll = net(**b)
            loss = ce(lt, torch.tensor([y_task[r["task"]] for r in rows])) + \
                args.live_weight * ce_live(ll, torch.tensor([y_live[r["live"]] for r in rows]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += float(loss) * len(rows)
        lt, ll = logits(dev)
        acc = float((lt.argmax(1) == dev_t).mean())
        live_acc = float((ll.argmax(1) == dev_l).mean())
        live_bal = live_balanced_recall(ll.argmax(1), dev_l)
        score = (round(acc + live_bal, 4), acc)       # task and live recall count equally
        print(f"  epoch {epoch + 1}: loss {total / len(tr):.4f}  dev task {acc:.4f}  dev live {live_acc:.4f}"
              f"  live bal-recall {live_bal:.4f}  ({time.time() - t0:.0f}s)")
        if best is None or score > best:
            best = score
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()

    # ── calibration + thresholds on dev ──
    lt, ll = logits(dev)
    temps = np.round(np.arange(0.3, 4.01, 0.05), 2)

    def nll(T):
        p = ft._softmax(lt / T)
        return -np.log(p[np.arange(len(dev_t)), dev_t] + 1e-12).mean()

    T = float(min(temps, key=nll))
    p = ft._softmax(lt / T)
    conf, ok = p.max(1), p.argmax(1) == dev_t
    high = threshold_for(conf, ok, HIGH_PRECISION_TARGET)
    medium = min(threshold_for(conf, ok, MEDIUM_PRECISION_TARGET), high)
    live_p = 1.0 - ft._softmax(ll)[:, 0]
    live_t = live_threshold_for(live_p, dev_l != 0)
    print(f"temperature={T}  bands high≥{high} medium≥{medium}  live≥{live_t}")

    # ── export ──
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    example = batch(dev[:2])
    fp32 = tmp / "model-fp32.onnx"
    torch.onnx.export(
        net, (example["input_ids"], example["attention_mask"], example["token_type_ids"]), str(fp32),
        input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["task_logits", "live_logits"],
        dynamic_axes={n: {0: "batch", 1: "seq"} for n in ("input_ids", "attention_mask", "token_type_ids")}
        | {"task_logits": {0: "batch"}, "live_logits": {0: "batch"}},
        opset_version=17, dynamo=False,
    )
    from onnxruntime.quantization import QuantType, quantize_dynamic
    quantize_dynamic(str(fp32), str(tmp / "model.onnx"), weight_type=QuantType.QInt8)
    fp32.unlink() if not args.keep_fp32 else None
    tok.save(str(tmp / "tokenizer.json"))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                                cwd=REPO_ROOT).stdout.strip()
    except OSError:
        commit = ""
    meta = {
        "tasks": list(ft.TASKS), "live": list(ft.LIVE), "base": args.base, "max_len": args.max_len,
        "onnx": "model.onnx", "threads": 2, "temperature": T,
        "thresholds": {"high": high, "medium": medium}, "live_threshold": live_t,
        "trained_at": datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
        "train": {"n": len(tr), "generated": args.generated, "public": args.public, "epochs": args.epochs, "best_dev": best,
                  "lr": args.lr, "batch": args.batch, "seed": seed, "live_weight": args.live_weight,
                  "live_balance": args.live_balance, "live_class_weights": np.round(w, 3).tolist()},
        # torch (fp32) dev predictions, to check the int8 export agrees
        "_dev_torch_argmax": lt.argmax(1).tolist(),
    }
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out


def report(out: Path, data: dict, latency: dict, parity: float) -> dict:
    meta = json.loads((out / "meta.json").read_text())
    metrics = {k: evaluate(v) for k, v in data.items() if k != "train" and v}
    meta.pop("_dev_torch_argmax", None)
    meta["metrics"] = {k: {kk: vv for kk, vv in v.items() if kk != "errors"} for k, v in metrics.items()}
    meta["metrics"]["latency_ms"] = latency
    meta["metrics"]["int8_vs_fp32_dev_agreement"] = parity
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    L = ["# Fine-tuned router — evaluation (serving path: int8 ONNX)\n",
         f"Trained {meta['trained_at']} on {meta['train']['n']} examples (generated: {meta['train']['generated']}). "
         f"Temperature {meta['temperature']}, bands HIGH ≥ {meta['thresholds']['high']} / MEDIUM ≥ "
         f"{meta['thresholds']['medium']}, live ≥ {meta['live_threshold']}.\n",
         f"Latency (1 query, CPU): p50 {latency['p50']} ms, p95 {latency['p95']} ms. int8 vs fp32 agreement on dev: {parity:.1%}.\n",
         "| Set | N | Task acc | HIGH prec (cov) | Unsure acc (N) | Live P / R | Task+live both right |",
         "|---|---|---|---|---|---|---|"]
    for k, m in metrics.items():
        L.append(f"| {k} | {m['n']} | {m['task_accuracy']:.1%} | {m['high_precision']} ({m['high_coverage']:.0%}) | "
                 f"{m['unsure_accuracy']} ({m['unsure_n']}) | {m['live_precision']} / {m['live_recall']} | {m['both_right']:.1%} |")
    for k in ("test", "probes", "topic-change"):
        if k in metrics:
            L.append(f"\n## Slices — {k}\n")
            L.append("| slice | N | accuracy |")
            L.append("|---|---|---|")
            for s, v in sorted(metrics[k]["slices"].items()):
                L.append(f"| {s} | {v['n']} | {v['accuracy']:.1%} |")
            L.append(f"\n### Errors — {k}\n")
            L.append("| query | ctx | gold | pred | conf | band |")
            L.append("|---|---|---|---|---|---|")
            for e in metrics[k]["errors"]:
                q = e["query"].replace("|", "\\|")
                L.append(f"| {q} | {'↩' if e['context'] else ''} | {e['gold']} | {e['pred']} | {e['conf']:.2f} | {e['band']} |")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n")
    return metrics


# ── comparison on the serving path ───────────────────────────────────────────
def _serving_rows(rows: list[dict], finetuned_dir: Path | None) -> list[dict]:
    """Run router.classify() (locks + learned router, or locks + this fine-tuned model) with
    task routes on. Returns per-item {task_ok, live_ok}, aligned with `rows`."""
    import asyncio

    from config.settings import settings
    from devtools import error_analysis as ea
    from router import router as rr

    settings.TASK_ROUTES_ENABLED = True
    settings.FINETUNED_ROUTER_ENABLED = finetuned_dir is not None
    ft.reset()
    rr._finetuned_tried = True                       # don't lazy-load settings' path
    if finetuned_dir is not None and not ft.load(finetuned_dir):
        raise SystemExit(f"✗ {finetuned_dir} failed to load")
    entries = [{"id": r["id"], "query": r["query"], "history": r["history"], "route": r["route"]} for r in rows]
    out = asyncio.run(ea.analyse(entries))
    ft.reset()
    return [{"task_ok": o["correct"], "live_ok": bool(o["live"]) == o["live_gold"],
             "both_ok": o["correct"] and bool(o["live"]) == o["live_gold"], "method": o["method"]} for o in out]


def paired_ci(a: list[bool], b: list[bool], n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (b − a) and its 95% paired-bootstrap interval (same items resampled for both)."""
    d = np.array(b, dtype=float) - np.array(a, dtype=float)
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def compare(data: dict, model_dirs: dict[int, Path], best: int) -> list[str]:
    from config.settings import settings
    from devtools.error_analysis import _init
    # the eval config (settings may already be imported, so env defaults alone aren't enough)
    settings.SEMANTIC_V2_ENABLED, settings.LEARNED_ROUTER_ENABLED, settings.RERANKER_ENABLED = True, True, False
    settings.LLM_CLASSIFIER_ENABLED = False
    _init()
    sets = [k for k in ("dev", "test", "probes", "topic-change", "real-dev", "real-test") if data.get(k)]
    base = {k: _serving_rows(data[k], None) for k in sets}
    cand = {s: {k: _serving_rows(data[k], d) for k in sets} for s, d in model_dirs.items()}

    def acc(rows, key):
        return float(np.mean([r[key] for r in rows]))

    L = ["## Serving path: current router vs fine-tuned (task routes on, locks included)\n",
         "Accuracy per seed; mean ± std across seeds. The seed shipped is the best on **dev** "
         f"(seed {best}); test / probes are report-only.\n",
         "| Set | N | metric | current | " + " | ".join(f"seed {s}" for s in model_dirs) + " | mean ± std |",
         "|---|---|---|---|" + "---|" * len(model_dirs) + "---|"]
    for k in sets:
        for key, name in (("task_ok", "task"), ("live_ok", "live need"), ("both_ok", "both")):
            vals = [acc(cand[s][k], key) for s in model_dirs]
            L.append(f"| {k} | {len(data[k])} | {name} | {acc(base[k], key):.1%} | "
                     + " | ".join(f"{v:.1%}" for v in vals) + f" | {np.mean(vals):.1%} ± {np.std(vals):.1%} |")
    L += ["\n### Difference, shipped seed − current (paired bootstrap 95% CI)\n",
          "An interval that excludes 0 is a real difference on that set; one that straddles 0 is not.\n",
          "| Set | N | task Δ [95% CI] | both Δ [95% CI] |", "|---|---|---|---|"]
    for k in sets:
        cells = []
        for key in ("task_ok", "both_ok"):
            m, lo, hi = paired_ci([r[key] for r in base[k]], [r[key] for r in cand[best][k]])
            cells.append(f"{m:+.1%} [{lo:+.1%}, {hi:+.1%}]")
        L.append(f"| {k} | {len(data[k])} | " + " | ".join(cells) + " |")
    return L


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--live-weight", type=float, default=1.0)
    ap.add_argument("--no-live-balance", dest="live_balance", action="store_false",
                    help="don't class-weight the live head's loss")
    ap.add_argument("--seeds", default="0", help="comma-separated; best on dev is shipped to --out")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="train on the first N rows only (smoke test)")
    ap.add_argument("--no-generated", dest="generated", action="store_false")
    ap.add_argument("--no-public", dest="public", action="store_false", help="leave out data/router/public labels")
    ap.add_argument("--keep-fp32", action="store_true")
    ap.add_argument("--no-compare", dest="compare", action="store_false", help="skip the serving-path comparison")
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--eval-only", action="store_true", help="skip training; evaluate the model in --out")
    args = ap.parse_args(argv)

    data = build_data(args.generated, args.public)
    print({k: len(v) for k, v in data.items()})
    out = Path(args.out)
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.eval_only:
        dirs = {seeds[0]: out}
    else:
        dirs = {}
        for seed in seeds:
            print(f"── seed {seed}")
            dirs[seed] = train(data, args, seed, out.with_name(f"{out.name}-seed{seed}") if len(seeds) > 1 else out)

    summary = {}
    for seed, d in dirs.items():
        if not ft.load(d):
            print(f"✗ {d} failed to load")
            return 1
        meta = json.loads((d / "meta.json").read_text())
        parity = 1.0
        if meta.get("_dev_torch_argmax"):
            preds = []
            for i in range(0, len(data["dev"]), 64):
                chunk = data["dev"][i:i + 64]
                preds += ft.predict_batch([r["query"] for r in chunk], [r["context"] for r in chunk])
            onnx_argmax = [ft.TASKS.index(max(p["task_probs"], key=p["task_probs"].get)) for p in preds]
            parity = round(float(np.mean(np.array(onnx_argmax) == np.array(meta["_dev_torch_argmax"]))), 4)
        times = []
        for r in (data["test"] * 2)[:200]:
            t0 = time.perf_counter()
            ft.predict_batch([r["query"]], [r["context"]])
            times.append((time.perf_counter() - t0) * 1000)
        latency = {"p50": round(float(np.percentile(times, 50)), 1), "p95": round(float(np.percentile(times, 95)), 1)}
        summary[seed] = report(d, data, latency, parity)
        ft.reset()
        m = summary[seed]
        print(f"seed {seed}: " + "  ".join(f"{k} {v['task_accuracy']:.3f}" for k, v in m.items())
              + f"  | p95 {latency['p95']} ms  int8≡fp32 {parity:.1%}")

    best = max(dirs, key=lambda s: (summary[s]["dev"]["both_right"], summary[s]["dev"]["task_accuracy"]))
    if len(dirs) > 1:
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(dirs[best], out)
        ft.load(out)
        m = json.loads((out / "meta.json").read_text())["metrics"]
        report(out, data, m["latency_ms"], m["int8_vs_fp32_dev_agreement"])
        ft.reset()
    if args.compare:
        lines = compare(data, dirs, best)
        REPORT.write_text(REPORT.read_text() + "\n" + "\n".join(lines) + "\n")
        print("\n".join(lines))
    print(f"→ {out} (seed {best})  ·  report {REPORT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
