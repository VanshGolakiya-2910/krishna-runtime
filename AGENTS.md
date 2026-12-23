# AGENTS.md

Guidance for AI coding agents (Claude Code, Codex, etc.) working in this repository. This is the shared source of truth — `CLAUDE.md` imports it.

## What This Is

Krishna Runtime is a deterministic inference orchestration layer that sits between Open WebUI and Ollama. It proxies `POST /api/chat` and `POST /api/generate` through a multi-stage routing pipeline that selects not just a model, but a full execution strategy (model · temperature · system_prompt · memory_mode · tools · tool_choice). Other allowlisted Ollama API routes are passed through unmodified; anything else gets a 403. It runs on port 11435; Ollama runs on 11434.

## Commands

Packaging is **uv**: dependencies live in `pyproject.toml` (runtime) and `[dependency-groups] dev`, pinned by `uv.lock`. There are no `requirements*.txt` files — don't recreate them. Python 3.11 (`.python-version`).

```bash
# Install / update the environment (.venv)
uv sync

# Add or change a dependency (updates pyproject.toml + uv.lock)
uv add <pkg>            # runtime
uv add --dev <pkg>      # dev only

# Run locally (development)
uv run uvicorn main:app --reload --port 11435

# Run tests
uv run pytest

# Run a single test file
uv run pytest tests/test_router_intents.py -v

# Run tests with coverage
uv run pytest --cov=. --cov-report=term-missing

# Run the routing corpus (slow, integration-level)
uv run pytest tests/routing_corpus/ -v
```

### Hardware profiles and local dev tools

A profile is an env file in `profiles/`, selected with `KRISHNA_PROFILE`. Precedence: real env vars → `.env` → profile → defaults. With `KRISHNA_PROFILE` unset, behaviour is unchanged (Docker deploy doesn't set it).

| Profile | Machine | Notes |
|---|---|---|
| `server-cpu` | HP Z230 server (deploy) | Mirrors `docker-compose.yml`'s `environment:`. `tests/test_profiles.py` fails on drift, so **change both together**. |
| `laptop-cpu` | dev laptop, CPU-only | `llama3.2:3b`, `qwen3:1.7b`, `qwen2.5-coder:1.5b`; Ollama on `localhost:11434` |
| `gpu-8gb` | RTX 5070 dev PC | Candidate models, not yet benchmarked |

```bash
uv run python -m devtools.hardware                                  # RAM/disk/GPU → suggested profile
uv run python -m devtools.route "query"                             # router decision + per-stage scores, no Ollama needed (-i, --json, --profile)
uv run python -m devtools.models --profile laptop-cpu [--pull] [--bench]   # status / pull (disk-checked) / benchmark → test-reports/
KRISHNA_PROFILE=laptop-cpu uv run uvicorn main:app --port 11435     # run against local Ollama
uv run python -m devtools.chat ["one-shot message"]                 # terminal chat through a running Krishna
# dashboard (dev profiles): http://localhost:11435/api/krishna/dashboard
uv run python -m devtools.label import chat-export.json             # real Open WebUI chats → pending labels (gitignored)
uv run python -m devtools.label import-traces                       # chats sent through local Krishna (logs/traces.ndjson) → pending labels
uv run python -m devtools.label accept tests/eval/labelling/pending-<date>.yaml   # reviewed → corpus/observed.yaml
```

`devtools/` is never imported by the runtime. `scripts/` is gitignored, so committed tooling goes in `devtools/`.

`fastembed` and `sympy` are regular dependencies, so they're always installed. Their features still stay off until you set the flag: `SEMANTIC_ENABLED` / `SEMANTIC_V2_ENABLED` for fastembed, `MATH_SOLVER_ENABLED` for sympy.

## Architecture

### Request Flow

```
Open WebUI → Krishna Runtime :11435 → Ollama :11434
```

`main.py` — FastAPI app. `/api/chat` and `/api/generate` go to `run_pipeline()`. Other allowlisted endpoints are passed through with hop-by-hop headers stripped; the rest get a 403.

`pipeline/orchestrator.py` — Entry point. Iterates `STAGES` from `pipeline/stages.py` in order.

### Pipeline Stages (`pipeline/stages.py`)

Each stage is a class with `applies(body, plan) → bool` and `async run(body, plan, ctx) → Response | ExecutionPlan | None`. Returning a `Response` short-circuits remaining stages.

| Stage | Fires when |
|-------|-----------|
| `SafetyStage` | `SAFETY_ENABLED` (default on) → logs injection signals; returns 429 to an IP with 5 detections in 5 min |
| `TitleDetectStage` | message starts with `<<KRISHNA:TITLE>>` sentinel → TITLE plan, skips router |
| `ManualOverrideStage` | `krishna_model` body field or `/model:tag ...` message prefix → OVERRIDE plan (LOCK), skips router |
| `ClassifyStage` | no plan yet → returns `ExecutionPlan` |
| `ModelSwapStage` | always → writes `plan.model` into body |
| `ToolRouterStage` | always → injects tools from route definition |
| `MathSolverStage` | MATH route + `MATH_SOLVER_ENABLED` |
| `TracebackEnricherStage` | CODING route → appends runtime context |
| `ContextTrimStage` | always → trims message history per `memory_mode` |
| `PromptBuilderStage` | always → injects system prompt, temperature, `think` |
| `InferenceStage` | always → tool loop, hallucination guard, or direct forward |

### Router Pipeline (`router/router.py` → `async classify()`)

Returns an `ExecutionPlan`. `classify()` is async (LLM classifier uses `httpx.AsyncClient`). Stages run in order:

| Stage | Module | Purpose |
|-------|--------|---------|
| 0 | `preprocess.py` | Builds `QueryContext` — tokens, structural flags |
| 1 | `locks.py` | Structural bypass: traceback/code/SQL/arithmetic → LOCK band |
| 1.5 | `structure.py` | Soft structural evidence scores |
| 2 | `semantic_v2.py` | fastembed cosine similarity (primary signal, behind `SEMANTIC_V2_ENABLED`) |
| 3 | `intents.py` | Regex pattern scoring per route |
| 4 | `domains.py` | Subject-area modifier scores |
| 5 | `context.py` | Conversational momentum bias from last N turns |
| 6 | `conflicts.py` | Dominant intent suppresses weaker ones |
| 7 | `confidence.py` | Weighted formula → final route + band |
| 7b | `learned.py` + `features.py` | Calibrated classifier over embedding + all stage scores; replaces 7 and 7.5 (behind `LEARNED_ROUTER_ENABLED`) |
| 7.5 | `reranker.py` | Cross-encoder reranker for close-call candidates (behind `RERANKER_ENABLED`; skipped when 7b decided) |
| 8 | `llm_classifier.py` | LLM rescue for LOW/MEDIUM band (behind `LLM_CLASSIFIER_ENABLED`) |
| 9 | `semantic.py` | fastembed v1, MEDIUM band only (legacy, behind `SEMANTIC_ENABLED`) |
| 10 | `planner.py` | Maps route + band → `ExecutionPlan` |

**Confidence formula (v1 / no semantic_v2):**
```
final = intent*0.35 + structure*0.20 + domain*0.15 + context*0.05 - conflict*0.25
        (+ semantic*0.30 — MEDIUM band only, when SEMANTIC_ENABLED)
```

**Bands:** LOCK (1.0 hard) → HIGH (≥0.40) → MEDIUM (≥0.20) → LOW (<0.20, falls back to GENERAL)

### Route Definitions (`routes/definitions/`)

Each route is a `RouteDefinition` dataclass registered via `RouteRegistry.register()`. This is the single source of truth for intent patterns, models, temperature, system prompts, tools, timeouts, and fallback models. `routes/__init__.py` imports all definition files to trigger registration.

`planner.py::build_plan()` reads `RouteRegistry.get(route)` — it never hardcodes model names directly. Model strings like `"MODEL_GENERAL"` resolve via `getattr(settings, ...)`, so they're overridable via env vars.

### Key Data Contracts

`QueryContext` (`preprocess.py`) — input to all router stages: `raw_text`, `cleaned_text`, `tokens`, `has_code_block`, `has_url`, `has_numbers`, `has_traceback`, `has_math_expression`, `has_sql`, `message_length`.

`ExecutionPlan` (`planner.py`) — output of router: `route`, `confidence`, `confidence_band`, `model`, `temperature`, `system_prompt`, `memory_mode` (standard/extended/off), `method` (lock/deterministic/semantic), `think`, `scores`.

`ExecutionTrace` (`pipeline/execution_trace.py`) — tracks what happened during inference: `planned_model`, `actual_model`, `fallback_fired`, `guard_triggered`, `tool_calls` (name/latency/success), `latency_ms`, `status_code`. Attached to the `RouteTrace` in the debug buffer as the `execution` field visible via `/api/krishna/debug`.

### Routes and Models

Source of truth is `routes/definitions/`. Current assignments from `config/settings.py`:

| Route | Model (MEDIUM/LOW) | Model (HIGH/LOCK) | Temp | Memory |
|-------|-------------------|-------------------|------|--------|
| GENERAL | `llama3.2:3b` | `llama3.2:3b` | 0.7 | standard |
| CODING | `qwen2.5-coder:3b` | `qwen2.5-coder:3b` | 0.2 | standard |
| MATH | `qwen2-math:1.5b` | `qwen2-math:1.5b` | 0.0 | standard |
| CREATIVE | `qwen3:4b` | `qwen3:4b` | 0.9 | extended |
| REASONING | `qwen3:4b` | `qwen3:8b` | 0.4 | extended |
| SEARCH | `llama3.2:1b` | `llama3.2:1b` | 0.3 | off |
| WEATHER | `llama3.2:1b` | `llama3.2:1b` | 0.3 | off |
| TITLE | `llama3.2:3b` | `llama3.2:3b` | 0.2 | off |

**Task routes (`TASK_ROUTES_ENABLED`, on in the dev profiles):** routing has two outputs, a task (GENERAL, CODING, MATH, CREATIVE, REASONING) and a live-info need (none, web, weather). "Who won the final?" is GENERAL + web; "use the newest pandas feature" is CODING + web. Until a model is trained with both heads, they come from the 7-way classifier: SEARCH/WEATHER probability folds into GENERAL, and its sum ≥ `LIVE_THRESHOLD` flags the need. The corpus keeps 7-way labels (SEARCH = GENERAL + web), and the eval folds them. The deploy (`server-cpu`) keeps the 7 routes.

TITLE is reachable only via the `<<KRISHNA:TITLE>>` sentinel (no intent/prototype patterns). OVERRIDE is not a registered route — it's built by `planner.build_override_plan()` for manual model selection.

REASONING is the only route with a dual model — `qwen3:4b` (MEDIUM/LOW), `qwen3:8b` (HIGH/LOCK). Both bands enable thinking.

### Model Selection (`MODEL_SELECTION`)

| Mode | Used by | How the model is chosen |
|---|---|---|
| `pinned` (default) | Docker deploy, `server-cpu` | route → `MODEL_*` setting (HIGH/LOCK REASONING → `MODEL_REASONING_ADVANCED`). Unchanged legacy behaviour. |
| `registry` | `laptop-cpu`, `gpu-8gb` | `ModelSwapStage` ranks **installed** models for the task (= route name lowercased) |

Registry mode details:
- **Score:** `strength[task] − swap_penalty×(not loaded) − size_penalty×GB`, with per-task multipliers from `config/models.yaml`. REASONING on HIGH/LOCK uses the quality multipliers, so a bigger, unloaded model can win.
- **Facts come from Ollama, cached** (`pipeline/model_catalog.py`): installed models and capabilities from `/api/tags` + `/api/show`, loaded models from `/api/ps`.
- **Logic:** `pipeline/model_select.py`, a pure function.
- **Filters:** memory budget (`MODEL_MEMORY_BUDGET_GB`), `MODEL_ALLOWLIST`, open circuits, embedding-only models.
- **Fallback:** the ranked list becomes the request's fallback chain (`fallback.set_request_chain`). If Ollama can't be queried, the pinned model is used.
- **Adding a model** = `ollama pull` + a `models.yaml` entry. Unlisted models get `default_strength`.
- **Inspect it:** `GET /api/krishna/models` (admin) shows the catalog and each route's pick with its reason. The pick is also recorded as `model_selection` in `/api/krishna/debug` traces.

### Think Mode

**Ollama only honours the top-level `think` request field; `options.think` is silently ignored** (verified 2026-12-22 on Ollama 0.40.25). Sending `think=true` to a model without the `thinking` capability is a 400.

- **Registry mode** (`_apply_think`): top-level `think` is sent only to thinking-capable models. The route's `think` is used, and routes that don't set it get `false`. That's why MATH on qwen3 went from 45 s to 8 s. A client's `think` (top-level or in options) wins.
- **Pinned mode** keeps the legacy `options.think` injection unchanged for the deploy. In practice it's a no-op, so qwen3 thinks on every route there. That includes CREATIVE and TITLE, despite their `think=False`.

| Route | `think` in route definition |
|-------|-------|
| REASONING (both bands) | `true` |
| CREATIVE, TITLE | `false` |
| others | unset (registry mode → `false` on thinking models) |

### Tool Routing

**Tools v2 (`TOOLS_V2_ENABLED`, on in the dev profiles):** tools live in a separate service, `tool-service/` (its own README, pyproject, tests). Krishna only talks to it over HTTP (`pipeline/tool_client.py`).
- **Which tools a route is offered:** `config/tool_policy.yaml`. The model decides whether to call them (native tool calling), and `pipeline/tool_loop.py` runs the loop.
- **Streaming:** every round streams. Tool calls are executed via the service, and results go back to the model labelled as external data.
- **Limits:** caps on rounds and tool time. After two failed calls in a row, tools are removed.
- **Sources:** a sources footer lists the cited `[n]` sources.
- **Required routes** (SEARCH, WEATHER) run their fallback tool if the model answers without calling one.
- **Small-model guards:**
  - Tools are sent only to models Ollama reports as `tools`-capable, and never to `weak_tool_callers`.
  - `fetch_url` is offered only when the message contains a URL.
  - A whole-reply JSON tool call written as text is recovered and never shown to the user.
- **Registry mode** picks only tool-capable models for required routes.
- **Mode A (`TOOL_MODE`):** for models that can't call tools.
  - The service's `/resolve` pre-runs tools: it extracts arguments from the text and runs a tool only if they're found.
  - Krishna puts the `<tool_results>` block right before the question, so the answer takes one model turn.
  - In `auto` (default), mode A is used for models without the `tools` capability and for `weak_tool_callers`. `native` turns it off; `resolve` forces it.
  - `/resolve` never runs `run_python`. Instead, when the user asks ("run it", "write … and run it"), Krishna runs the Python from the message, the previous reply or the new answer itself and shows the real output (`pipeline/code_run.py`). Extraction is measured on `tool-service/tests/resolve_corpus.yaml` (gated) and `resolve_heldout.yaml` (report only, never tune on it).
- **Service down:** the request proceeds without tools.
- **MCP:** the tool service also serves the same tools at `/mcp` (Streamable HTTP) for agents and MCP clients. See `tool-service/README.md`.

**Legacy (`TOOLS_ENABLED`, deploy):** SEARCH/WEATHER tools in `tools/builtin/`, registered via `@tool` in `tools/registry.py`. `InferenceStage._run_with_tools()` runs up to 3 rounds. To be removed once v2 is proven.

### Feature Flags (`config/settings.py`)

All flags default to `False` except `SAFETY_ENABLED` and `INTERSTITIAL_ENABLED` (both `True`). Enable one at a time:

| Flag | What it activates |
|------|-------------------|
| `SEMANTIC_V2_ENABLED` | fastembed embedding-first routing (replaces intent regex as primary signal) |
| `RERANKER_ENABLED` | cross-encoder reranker breaks ties between top-2 semantic candidates |
| `LLM_CLASSIFIER_ENABLED` | small LLM rescues LOW/MEDIUM band misroutes |
| `SEMANTIC_ENABLED` | legacy fastembed v1, MEDIUM band only |
| `MATH_SOLVER_ENABLED` | sympy symbolic math (AST eval always on) |
| `TOOLS_ENABLED` | tool call loop — SearXNG `web_search` + `get_weather` |
| `HALLUCINATION_GUARD_ENABLED` | stream buffer → uncertainty detection → SearXNG RAG fallback |
| `DEBUG_ROUTING` | full prompt trace per request at DEBUG level (router loggers only) |
| `SHADOW_ROUTER_ENABLED` | runs classify() a second time in a thread pool, logs disagreements |
| `LEARNED_ROUTER_ENABLED` | learned router from `LEARNED_ROUTER_PATH` (`config/router_model.npz`); needs fastembed. When it decides, the reranker and LLM classifier are skipped |
| `AUTH_ENABLED` | Bearer auth — `AUTH_TOKEN` for inference, `ADMIN_TOKEN` for `/api/krishna/*` admin routes |
| `INTERSTITIAL_ENABLED` | streams "Searching the web..." style notices before slow ops (default on) |
| `TOOLS_V2_ENABLED` | tools via the tool service (`TOOL_SERVICE_URL`, `TOOL_SERVICE_TOKEN`, `TOOL_POLICY_PATH`); takes over from `TOOLS_ENABLED`. `TOOL_MODE`: `auto` (default) / `native` / `resolve` (mode A) |
| `TASK_ROUTES_ENABLED` | routes are task types only (GENERAL/CODING/MATH/CREATIVE/REASONING); SEARCH/WEATHER become a live-info need (`plan.live` = web/weather, threshold `LIVE_THRESHOLD`) whose tool policy is added to the task route's (`live:` in `config/tool_policy.yaml`). See `router/live.py` |
| `FINETUNED_ROUTER_ENABLED` | fine-tuned two-head router from `FINETUNED_ROUTER_PATH` (`models/router-ft/`, int8 ONNX, not committed). Predicts task + live need and reads the previous turn. When it loads, it replaces the learned router; it's loaded lazily on the first request. Train with `devtools.train_finetuned` |
| `CODE_SOLVE_ENABLED` | MATH questions the exact solver can't answer (`pipeline/code_solve.py`): the best coding model writes a program, the tool service's sandbox runs it, and the route's model answers from the output. If the program fails, the next model tries (2 attempts), then the normal path. The code and output are shown, since a program can run and still be wrong. Needs `TOOLS_V2_ENABLED` |
| `CHECK_ENABLED` | answer checks (`check/`): verifies a finished answer and adds a one-line footer. `CHECK_LEVEL`: `cheap` (arithmetic steps in MATH/REASONING) / `full` (also runs CODING answers' Python in the tool service's sandbox). `CHECK_MAX_RETRIES`, `CHECK_VOTE_SAMPLES`: extra generations, non-streaming only, `0` = off |
| `DASHBOARD_ENABLED` | dev dashboard at `/api/krishna/dashboard`; traces keep full query text. `TRACE_LOG_PATH` = NDJSON trace history (`""` = off), `LABEL_DIR` = where its labels go |
| `MODEL_SELECTION` | `pinned` (default) or `registry`; see Model Selection. Tuning: `MODEL_MEMORY_BUDGET_GB`, `MODEL_SWAP_PENALTY`, `MODEL_SIZE_PENALTY_PER_GB`, `MODEL_ALLOWLIST`, `MODEL_REGISTRY_PATH` |

### Middleware (`middleware/`, registered in `main.py`)

Outermost first: `RequestIdMiddleware` (honours/sets `X-Request-Id`) → `ResponseMetadataMiddleware` → `AuthMiddleware` → `ErrorEnvelopeMiddleware`.

### Hallucination Guard

Fires on GENERAL and REASONING only. Buffers first ~800 chars of stream, scans for uncertainty phrases. On detection: discards buffer, fetches SearXNG results, re-submits with results injected as RAG context (no tools).

### Answer Checking (`check/`, `CHECK_ENABLED`)

- **Not a pipeline stage.** `InferenceStage` returns the `Response` that ends the pipeline, so it passes its response through `check.runner.apply()`. Anything that must happen after generation has to hook in there.
- **Streaming:** text passes straight through; the footer goes out just before the final `done` chunk. Non-streaming answers may also be retried or voted on.
- **`check/math.py`** verifies each `a op b = c` step written in the answer, not the final answer: questions sympy can solve are answered by `MathSolverStage` and never reach a model.
- **`check/code.py`** runs the answer's Python in the sandbox. `assert` lines in the user's message are used as tests.
- **`skipped` means "can't judge"** and shows nothing. A false alarm costs more than a miss, so ambiguous cases must be skipped. Every rule needs a case in `tests/test_check.py`.
- The result is `execution.check` in the trace.

```bash
uv run python -m devtools.eval_answers --system llama3.2:3b     # bare model on tests/eval/answers (needs Ollama + tool service)
uv run python -m devtools.eval_answers --system krishna --set CHECK_ENABLED=true   # through Krishna, in-process
uv run python -m devtools.eval_answers --report [--split test]  # compare; decide on dev, only report test
```

### Observability

**Dev dashboard** (`DASHBOARD_ENABLED`, on in the dev profiles): `http://localhost:11435/api/krishna/dashboard`.
- Health of Ollama, the tool service, SearXNG and the sandbox; loaded models; active config.
- Latency, time-to-first-token and tok/s per route and per model; route and confidence-band mix; tool success rates and recent calls (from any caller: Krishna, mode A, MCP).
- A live request feed. Click a row for the full trace: per-stage router scores, the learned router's top 3, model-selection candidates, tools and timings. `#trace=<id>` links straight to one request.
- **"Was the route right?" buttons** write `tests/eval/labelling/pending-dashboard.yaml` (gitignored), the same format `devtools.label accept` reads.
- Code: `dashboard/` (static page plus `api.py`). The data endpoints are admin paths; the page itself has no data.
- **Architecture page** (`/api/krishna/dashboard/architecture`): the pipeline and router stages, services, routes and flags. Each item shows its on/off state and live stats, and a request can be picked to see which stages it went through. Structure is read from the code; the descriptions are in `dashboard/architecture.py`. **When you add or remove a pipeline stage, router stage or flag, update that file.** `tests/test_dashboard.py` fails if you don't.
- History survives restarts via `TRACE_LOG_PATH` (`logs/traces.ndjson`, gitignored). It's append-only, written when a request is routed and again when its response finishes; readers keep the last record per id.
- With the dashboard on, traces keep the **full query text** (needed for labelling). Keep it off wherever privacy matters.

- `GET /api/krishna/debug?n=20` — last N route traces from in-memory ring buffer
- `GET /api/krishna/stats` — aggregated route counts, confidence bands, latency
- `GET /api/krishna/tools` · `/health` · `/config` · `/models` — registered tools, dependency health, route config summary, model selection
- `ExecutionTrace` finishes when a streamed response's **last chunk** is sent (`_finalize_trace`). It records `latency_ms`, `ttft_ms`, `eval_count` and `gen_tok_s` from Ollama's final chunk.
- `router/trace.py` — `RouteTrace` dataclass + `TraceBuffer` ring buffer
- `tests/eval/` — offline routing accuracy eval + regression gates (gates run on the held-out **test** split)

### Learned Router and the Eval Data Discipline

`devtools/eval_data.py` is the single source of truth for splits, shared by the eval and the trainer:
- **Stable hash split** of each corpus entry id: 60% train / 20% dev / 20% test. Adding entries never reshuffles existing ones.
- **Leakage guard:** entries that duplicate or near-duplicate (cosine ≥ 0.95) a `config/prototypes.yaml` phrase are forced into train. Exact and near-duplicate corpus entries are grouped so twins always share a split.
- **Use of splits:** train (+ prototypes) fits weights; dev chooses hyperparameters, calibration temperature and band thresholds; **test is only ever reported**. Never tune on test.
- **Generated training data** (`data/router/`, labelling guide in its README): two labels per example, task and live need. It's train-only and never part of an eval split. `devtools/train_data.py` drops anything near-duplicating corpus dev/test, real entries (cosine ≥ 0.92) or the slice probes (≥ 0.80, stricter, since probes are the independent check).
- **Topic-change set** (`tests/eval/topic_change/`): topic switches and real follow-ups after a realistic exchange. Report-only, like the probes, and reported on its own by `devtools.train_finetuned`.
- **Real queries** (`source: observed`, accepted via `devtools.label`) follow the same split and are also reported on their own as real-train / real-dev / real-test in `tests/eval/reports/latest.md`. Real-test is the main routing scoreboard (phase 5); the synthetic test split is the regression gate.

```bash
uv run python -m devtools.eval_data                       # split sizes + leakage report
uv run python -m devtools.train_router                    # retrain → config/router_model.npz (commit it)
SEMANTIC_V2_ENABLED=true LEARNED_ROUTER_ENABLED=true RERANKER_ENABLED=false uv run pytest tests/eval/ -v
uv run python -m devtools.eval_escalation --model <tag>   # does LLM escalation help? (needs Ollama)
uv run python -m devtools.error_analysis                  # confusion matrix, slices, per-signal blame (dev / real-dev; never test)
uv run python -m devtools.error_analysis --source probes  # tests/eval/probes/ — slice probes, never trained on
uv run python -m devtools.train_data                      # data/router/ generated training set: task × live counts, leakage guard
uv sync --group train && uv run --group train python -m devtools.train_finetuned   # fine-tune the two-head router → models/router-ft/ (CPU, ~15 min)
```

**Retrain after** changing the corpus, the prototypes, or any stage that feeds `router/features.py` (intents, domains, structure, context, conflicts, semantic_v2). `tests/test_learned_router.py` fails if the shipped model no longer matches the feature layout, or if train-time and serve-time features diverge. scikit-learn is dev-only; serving is numpy.

## Deployment

```
Browser → Cloudflare Tunnel → Nginx → Open WebUI :7860
  → Krishna Runtime :11435 (Docker, krishna-net)
  → Ollama :11434 (systemd, 172.17.0.1, docker0 only)
```

Ollama is bound to `172.17.0.1` (the `docker0` bridge IP). Docker containers reach it at that address; host processes cannot use `localhost:11434`. Always prefix host-side CLI commands: `OLLAMA_HOST=172.17.0.1:11434 ollama list`.

CI/CD: push to `main` → self-hosted GitHub Actions runner → `docker compose down && docker compose up -d --build`.

## Working Rules for Agents

- **Route system prompts target small local models** (1.5b–8b llama/qwen), not frontier models. Keep them short, literal, and example-driven; don't rewrite them in a style that only large models follow.
- **Routing changes need evidence.** After touching `routes/definitions/`, `router/`, or `config/prototypes.yaml`, run `uv run pytest tests/eval/ -v` and compare against `tests/eval/baselines/` — the regression gates are what catch misroutes.
- **Models and thresholds live in `config/settings.py` / route definitions** — never hardcode a model name in a stage or the planner.
- **New feature flags default to `False`** so existing deployments are unaffected, and get a row in the flag table above.
- **Keep diffs scoped.** Don't refactor neighbouring code, rename modules, or reformat files unless asked; make the smallest change that fixes the problem and say what you verified (which tests ran, which didn't).
- Ollama isn't reachable on `localhost` from the host — use `OLLAMA_HOST=172.17.0.1:11434` (see Deployment).
