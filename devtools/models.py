"""Model setup + benchmark for a hardware profile.

    uv run python -m devtools.models --profile laptop-cpu            # status: installed / missing
    uv run python -m devtools.models --profile laptop-cpu --pull     # pull missing (disk-checked)
    uv run python -m devtools.models --profile laptop-cpu --bench    # tok/s, load time, GPU offload

Bench reports go to test-reports/bench-<profile>-<date>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path

import httpx

from devtools import apply_profile, hardware

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_PROMPT = (
    "Explain in about 120 words why the sky appears blue, "
    "then give one everyday example of the same effect."
)
BENCH_TOKENS = 128


def profile_models(settings) -> list[str]:
    """Distinct models a profile actually uses (MODEL_* + LLM classifier if enabled)."""
    names = [v for k, v in settings.model_dump().items() if k.startswith("MODEL_") and v]
    if settings.LLM_CLASSIFIER_ENABLED:
        names.append(settings.LLM_CLASSIFIER_MODEL)
    return list(dict.fromkeys(names))


def _normalize(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def installed(client: httpx.Client) -> dict[str, int]:
    rsp = client.get("/api/tags")
    rsp.raise_for_status()
    return {_normalize(m["name"]): m.get("size", 0) for m in rsp.json().get("models", [])}


def registry_size_gb(name: str) -> float | None:
    """Download size from the public Ollama registry manifest; None if unknown."""
    repo, _, tag = _normalize(name).partition(":")
    if "/" not in repo:
        repo = f"library/{repo}"
    try:
        rsp = httpx.get(
            f"https://registry.ollama.ai/v2/{repo}/manifests/{tag}",
            headers={"Accept": "application/vnd.docker.distribution.manifest.v2+json"},
            timeout=10,
        )
        rsp.raise_for_status()
        m = rsp.json()
        total = sum(layer.get("size", 0) for layer in m.get("layers", [])) + m.get("config", {}).get("size", 0)
        return round(total / 1024**3, 2)
    except (httpx.HTTPError, ValueError):
        return None


def pull(client: httpx.Client, name: str, min_free_gb: float) -> bool:
    size = registry_size_gb(name)
    free = hardware.disk_free_gb()
    if size is not None and free - size < min_free_gb:
        print(f"  ✗ {name}: needs {size} GB, {free} GB free, keeping {min_free_gb} GB margin — skipped")
        return False
    if size is None and free < min_free_gb + 5:
        print(f"  ✗ {name}: size unknown and only {free} GB free — skipped")
        return False

    print(f"  ↓ {name} ({size if size is not None else '?'} GB)")
    last = ""
    with client.stream("POST", "/api/pull", json={"model": name, "stream": True}, timeout=None) as rsp:
        for line in rsp.iter_lines():
            if not line:
                continue
            ev = json.loads(line)
            if ev.get("error"):
                print(f"\n  ✗ {name}: {ev['error']}")
                return False
            status = ev.get("status", "")
            if ev.get("total"):
                status = f"{status} {100 * ev.get('completed', 0) / ev['total']:.0f}%"
            if status != last:
                print(f"\r    {status:<60}", end="", flush=True)
                last = status
    print(f"\r  ✓ {name}{'':<60}")
    return True


def _generate(client: httpx.Client, name: str, think: bool | None) -> httpx.Response:
    # Unique prefix per call: otherwise the warm run reuses the cached prompt and
    # prompt tok/s is wildly inflated.
    body = {
        "model": name, "prompt": f"[run {uuid.uuid4().hex[:8]}] {BENCH_PROMPT}",
        "stream": False, "keep_alive": "2m",
        "options": {"num_predict": BENCH_TOKENS, "temperature": 0},
    }
    if think is not None:
        body["think"] = think
    return client.post("/api/generate", json=body, timeout=600)


def bench_one(client: httpx.Client, name: str) -> dict:
    client.post("/api/generate", json={"model": name, "keep_alive": 0}, timeout=60)  # unload → cold start

    # think=False keeps thinking models comparable; models without thinking reject the flag
    think: bool | None = False
    rsp = _generate(client, name, think)
    if rsp.status_code == 400:
        think = None
        rsp = _generate(client, name, think)
    rsp.raise_for_status()
    cold = rsp.json()

    warm = _generate(client, name, think).json()   # loaded now → steady-state speeds

    ps = {m["name"]: m for m in client.get("/api/ps").json().get("models", [])}
    loaded = ps.get(_normalize(name), {})
    size, vram = loaded.get("size", 0), loaded.get("size_vram", 0)

    def per_s(count, ns):
        return round(count / (ns / 1e9), 1) if count and ns else None

    return {
        "model": name,
        "load_s": round(cold.get("load_duration", 0) / 1e9, 2),
        "gen_tok_s": per_s(warm.get("eval_count"), warm.get("eval_duration")),
        "prompt_tok_s": per_s(warm.get("prompt_eval_count"), warm.get("prompt_eval_duration")),
        "ttft_warm_s": round((warm.get("load_duration", 0) + warm.get("prompt_eval_duration", 0)) / 1e9, 2),
        "tokens": warm.get("eval_count"),
        "mem_gb": round(size / 1024**3, 2),
        "gpu_fraction": round(vram / size, 2) if size else None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", required=True, help="hardware profile (profiles/<name>.env)")
    ap.add_argument("--pull", action="store_true", help="pull missing models")
    ap.add_argument("--bench", action="store_true", help="benchmark installed profile models")
    ap.add_argument("--min-free-gb", type=float, default=5.0, help="disk to keep free when pulling")
    args = ap.parse_args(argv)

    apply_profile(args.profile)
    from config.settings import settings

    hw = hardware.probe()
    print(f"profile={args.profile}  ollama={settings.OLLAMA_BASE_URL}  "
          f"ram={hw['ram_gb']}GB  disk_free={hw['disk_free_gb']}GB  "
          f"gpu={[g['vendor'] for g in hw['gpus']] or 'none'}  suggested={hw['suggested_profile']}")

    client = httpx.Client(base_url=settings.OLLAMA_BASE_URL, timeout=30)
    try:
        have = installed(client)
    except httpx.HTTPError as e:
        print(f"✗ Ollama not reachable at {settings.OLLAMA_BASE_URL}: {e}")
        return 1

    wanted = profile_models(settings)
    missing = [m for m in wanted if _normalize(m) not in have]
    for m in wanted:
        state = "missing" if m in missing else f"installed ({have[_normalize(m)] / 1024**3:.1f} GB)"
        print(f"  {m:<24} {state}")

    if args.pull and missing:
        print("\npulling:")
        for m in missing:
            pull(client, m, args.min_free_gb)
        have = installed(client)

    if args.bench:
        targets = [m for m in wanted if _normalize(m) in have]
        print(f"\nbench ({BENCH_TOKENS} tokens, temperature 0):")
        print(f"  {'model':<24} {'load_s':>7} {'gen tok/s':>10} {'prompt tok/s':>13} {'mem GB':>7} {'on GPU':>7}")
        results = []
        for m in targets:
            try:
                r = bench_one(client, m)
            except httpx.HTTPError as e:
                print(f"  {m:<24} failed: {e}")
                continue
            results.append(r)
            gpu = f"{r['gpu_fraction']:.0%}" if r["gpu_fraction"] is not None else "?"
            print(f"  {m:<24} {r['load_s']:>7} {r['gen_tok_s'] or '?':>10} "
                  f"{r['prompt_tok_s'] or '?':>13} {r['mem_gb']:>7} {gpu:>7}")
        out = REPO_ROOT / "test-reports" / f"bench-{args.profile}-{datetime.now():%Y-%m-%d}.json"
        out.parent.mkdir(exist_ok=True)
        out.write_text(json.dumps({
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "profile": args.profile, "hardware": hw,
            "env": {k: v for k, v in os.environ.items() if k.startswith(("OLLAMA_", "GGML_"))},
            "prompt": BENCH_PROMPT, "results": results,
        }, indent=2))
        print(f"\nreport → {out.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
