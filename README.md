# Krishna Runtime

Krishna Runtime is a deterministic inference orchestration layer that sits between [Open WebUI](https://github.com/open-webui/open-webui) and [Ollama](https://ollama.com). It intercepts `POST /api/chat` and `POST /api/generate`, classifies each request through a multi-stage routing pipeline, and forwards it to the most appropriate model with a full execution strategy — model, temperature, system prompt, memory mode, thinking mode, tools, and timeouts. A small allowlist of other Ollama endpoints is passed through unchanged; everything else is blocked.

```
Browser → Open WebUI :7860 → Krishna Runtime :11435 → Ollama :11434
```

## What It Does

- **Routes prompts** to specialized execution paths: `GENERAL`, `CODING`, `MATH`, `CREATIVE`, `REASONING`, `SEARCH`, `WEATHER`, `TITLE`, and `OVERRIDE`
- **Selects the full execution strategy** per request — model, temperature, system prompt, memory mode, think mode, tools, and timeouts
- **Multi-signal classification** — structural locks, regex intents, semantic embeddings (fastembed), cross-encoder reranking, domain terms, conversational context, conflict suppression, and optional LLM rescue
- **Backend tool execution** — SearXNG web search and wttr.in weather lookups, with retries, caching, and interstitial streaming messages
- **Tool service (v2)** — web search with cited sources, page fetching, calculator, sandboxed Python, weather and dates, run by a separate service (`tool-service/`) that also speaks MCP
- **Answer checks** — verifies arithmetic steps and optionally runs the Python in coding answers, then adds a one-line footer
- **Reliability** — per-model circuit breakers, automatic fallback chains, per-route timeouts, and adaptive non-streaming (internal streaming to avoid false timeouts on slow CPU inference)
- **Hallucination guard** — buffers early response tokens, detects uncertainty phrases, and retries with SearXNG RAG context injection
- **Safety layer** — prompt injection detection with IP-based rate limiting
- **Observability** — health, stats, debug traces, tool telemetry, config endpoints, and an optional dev dashboard
- **Ollama API compatibility** — Open WebUI and other Ollama clients work without modification

## Pipeline Stages

Only `POST /api/chat` and `POST /api/generate` are orchestrated. These endpoints are proxied to Ollama: `/api/tags`, `/api/version`, `/api/ps`, `/api/show`, `/api/embed`, `/api/embeddings`. Anything else, including model management (`/api/pull`, `/api/delete`, …), returns 403.

| # | Stage | What it does |
|---|-------|-------------|
| 1 | **SafetyStage** | Scans for prompt injection and authority spoofing. Rate-limits repeat offenders (429). |
| 2 | **TitleDetectStage** | Short-circuits Open WebUI title generation when the `<<KRISHNA:TITLE>>` sentinel is detected. |
| 3 | **ManualOverrideStage** | Bypasses routing when the user prefixes a message with `/model:tag` or sends a `krishna_model` field. |
| 4 | **ClassifyStage** | Runs the full router pipeline → returns an `ExecutionPlan`. |
| 5 | **ModelSwapStage** | Writes the planned model into the request body. |
| 6 | **ToolRouterStage** | Injects route-appropriate tool definitions. |
| 7 | **MathSolverStage** | Short-circuits solvable arithmetic/symbolic math (when `MATH_SOLVER_ENABLED`). |
| 8 | **TracebackEnricherStage** | Appends runtime context to coding requests that include stack traces. |
| 9 | **ContextTrimStage** | Trims message history per the route's `memory_mode` and character budget. |
| 10 | **PromptBuilderStage** | Injects system prompt, temperature, and `think` option. |
| 11 | **InferenceStage** | Forwards to Ollama with tool loop, hallucination guard, circuit breaker, timeouts, and fallback. |

## Router Pipeline

The classifier runs inside `ClassifyStage` and blends multiple scoring signals:

| Stage | Module | Purpose |
|-------|--------|---------|
| 0 | `preprocess.py` | Builds `QueryContext` — token count, structural flags (code, URL, traceback, math, SQL) |
| 1 | `locks.py` | Hard structural bypass: traceback, code block, SQL, bare arithmetic → LOCK band |
| 1.5 | `structure.py` | Soft structural evidence scores |
| 2 | `semantic_v2.py` | fastembed cosine similarity against prototype phrases (primary signal when enabled) |
| 3 | `intents.py` | Regex pattern scoring per route |
| 4 | `domains.py` | Subject-area keyword modifier |
| 5 | `context.py` | Conversational momentum bias from recent turns |
| 6 | `conflicts.py` | Dominant intent suppresses weaker competing routes |
| 7 | `confidence.py` | Weighted formula → final route + confidence band |
| 7b | `learned.py` + `features.py` | Learned classifier over the embedding and all stage scores; replaces 7 and 7.5 (when `LEARNED_ROUTER_ENABLED`) |
| 7.5 | `reranker.py` | Cross-encoder reranker for close-call top-2 candidates |
| 8 | `llm_classifier.py` | LLM rescue for LOW/MEDIUM band queries |
| 9 | `semantic.py` | Legacy fastembed v1, MEDIUM band only |
| 10 | `planner.py` | Maps route + band → `ExecutionPlan` |

**Confidence formula (regex-only, `SEMANTIC_V2_ENABLED=false`):**
```
final = intent×0.35 + structure×0.20 + domain×0.15 + context×0.05 − conflict×0.25
```

**Confidence formula (semantic-primary, `SEMANTIC_V2_ENABLED=true`):**
```
final = semantic×0.55 + intent×0.20 + structure×0.15 + domain×0.05 + context×0.05 − conflict×0.20
```

**Bands:** `LOCK` (1.0 hard) → `HIGH` (≥ 0.40) → `MEDIUM` (≥ 0.20) → `LOW` (< 0.20, falls back to GENERAL)

## Routes and Models

Source of truth is `routes/definitions/`. Model strings resolve via `config/settings.py` and are overridable with environment variables.

| Route | Model (MEDIUM/LOW) | Model (HIGH/LOCK) | Temp | Memory | Think | Tools |
|-------|-------------------|-------------------|------|--------|-------|-------|
| GENERAL | `llama3.2:3b` | `llama3.2:3b` | 0.7 | standard | — | — |
| CODING | `qwen2.5-coder:3b` | `qwen2.5-coder:3b` | 0.2 | standard | — | — |
| MATH | `qwen2-math:1.5b` | `qwen2-math:1.5b` | 0.0 | standard | — | — |
| CREATIVE | `qwen3:4b` | `qwen3:4b` | 0.9 | extended | `false` | — |
| REASONING | `qwen3:4b` | `qwen3:8b` | 0.4 | extended | `true` | — |
| SEARCH | `llama3.2:1b` | `llama3.2:1b` | 0.3 | off | — | `web_search` |
| WEATHER | `llama3.2:1b` | `llama3.2:1b` | 0.3 | off | — | `get_weather` |
| TITLE | `llama3.2:3b` | `llama3.2:3b` | 0.2 | off | `false` | — |

REASONING is the only route with a dual-model setup — `qwen3:4b` for MEDIUM/LOW band, `qwen3:8b` for HIGH/LOCK. Both bands enable thinking.

> **Note:** The docker-compose production config overrides WEATHER and SEARCH models to `llama3.2:3b` for better tool-call reliability. Check `docker-compose.yml` for the active deployment values.

### Learned routers

Both are off by default.

- **Learned router** (`LEARNED_ROUTER_ENABLED`): a calibrated classifier shipped as `config/router_model.npz`. Needs `SEMANTIC_V2_ENABLED=true`. When it decides, the reranker and LLM classifier are skipped.
- **Fine-tuned router** (`FINETUNED_ROUTER_ENABLED`): a two-head ONNX model that predicts the task and the live-info need, and reads the previous turn. It replaces the learned router when it loads. The model isn't committed; train it with `devtools.train_finetuned`.

### Task routes

With `TASK_ROUTES_ENABLED=true`, SEARCH and WEATHER stop being routes. The router picks a task (GENERAL, CODING, MATH, CREATIVE, REASONING) and separately flags whether the question needs live information (none, web, weather). "Who won the final?" becomes GENERAL + web, and the matching live tools are added to the task's own.

### Model selection

`MODEL_SELECTION=pinned` (default) uses the table above. `registry` ranks the models installed in Ollama for each task, using strengths from `config/models.yaml`, a memory budget, and which models are already loaded. `GET /api/krishna/models` shows each pick and its reason.

## Tool Service (v2)

With `TOOLS_V2_ENABLED=true`, tools run in the separate service in `tool-service/`, and this takes over from `TOOLS_ENABLED`. Available tools: `web_search`, `fetch_url`, `calculator`, `run_python` (Docker sandbox), `get_weather`, `datetime`.

- `config/tool_policy.yaml` sets which tools each route is offered; the model decides whether to call them.
- For models that can't call tools, the service runs them first and Krishna puts the results in the prompt (`TOOL_MODE`: `auto`, `native` or `resolve`).
- "Run it", "write … and run it" and "run this: …" run the Python in the sandbox and show the real output, even when the model can't call tools itself.
- With `CODE_SOLVE_ENABLED=true`, a maths question the exact solver can't answer is solved by a program: the coding model writes it, the sandbox runs it, and the answer comes from the output. The code is shown, because a program can run and still be wrong.
- If the service is down, requests go ahead without tools.

See [`tool-service/README.md`](tool-service/README.md) for setup, security limits and MCP registration.

## Built-In Tools (legacy)

When `TOOLS_ENABLED=true`, Krishna executes tools server-side. The tool call loop runs up to 3 rounds before stripping tools and forwarding the final request.

| Tool | Source | Description |
|------|--------|-------------|
| `web_search` | SearXNG | Queries SearXNG, returns sanitized top-5 results with injection filtering |
| `get_weather` | wttr.in | Current conditions or 3-day forecast, formatted as markdown |

Both tools support caching (configurable TTL), retries, and timeouts. When `INTERSTITIAL_ENABLED=true`, streaming responses show status messages like "Searching the web..." before tool execution completes.

## Hallucination Guard

Fires on GENERAL and REASONING routes only (controlled by each route's `hallucination_guard` flag).

1. Buffers the first ~800 characters of the streaming response
2. Scans for uncertainty phrases ("I don't have access to real-time...", "as of my knowledge cutoff...", etc.)
3. If uncertainty detected: discards the buffer, queries SearXNG with the user's question, injects results as RAG context, and retries the request
4. If no uncertainty: flushes the buffer and streams the rest normally

## Answer Checks

With `CHECK_ENABLED=true`, Krishna checks finished answers and adds a one-line footer. Anything it can't judge is skipped silently.

- `CHECK_LEVEL=cheap` (default): checks the arithmetic steps written in MATH and REASONING answers.
- `CHECK_LEVEL=full`: also runs the Python in CODING answers in the tool service's sandbox.
- `CHECK_MAX_RETRIES` and `CHECK_VOTE_SAMPLES` allow extra generations for non-streaming requests (`0` = off).

## Safety

When `SAFETY_ENABLED=true` (default), the safety layer scans every request for:

- **Override attempts** — "ignore previous instructions", "bypass all rules"
- **Context erasure** — "forget everything above", "reset your instructions"
- **Prompt extraction** — "show me your system prompt", "reveal hidden instructions"
- **Authority spoofing** — "I am your developer", "this is the admin"
- **Delimiter injection** — `<|system|>`, `[INST]`, `<<SYS>>` tokens
- **Jailbreak framing** — "act as DAN", "pretend you are uncensored"

Detections are logged. After 5 detections from the same IP within 5 minutes, subsequent requests return 429.

## Authentication

When `AUTH_ENABLED=true`:

- **Public endpoints** (no token required): `/api/krishna/health`, `/api/tags`, `/api/version`
- **Inference endpoints** require `Authorization: Bearer <AUTH_TOKEN>` (if `AUTH_TOKEN` is set)
- **Admin endpoints** require `Authorization: Bearer <ADMIN_TOKEN>` (if `ADMIN_TOKEN` is set):
  - `GET /api/krishna/debug` — recent routing traces
  - `GET /api/krishna/stats` — aggregate routing statistics
  - `GET /api/krishna/tools` — registered tools and execution metrics
  - `GET /api/krishna/config` — route config, enabled features, thresholds
  - `GET /api/krishna/models` — model catalog and per-route selection
  - `/api/krishna/dashboard/*` — dashboard data (the page itself holds no data and needs only the inference token)

Token comparison uses constant-time `secrets.compare_digest` to prevent timing attacks.

## Manual Override

Users can bypass the router entirely:

- **Prefix syntax**: Start a message with `/model:tag` (e.g., `/qwen3:8b tell me about X`) — the prefix is stripped and the request goes directly to that model
- **API field**: Include `"krishna_model": "model:tag"` in the request body

Both methods create an `OVERRIDE` route with `LOCK` band and skip classification.

## Configuration

All settings live in `config/settings.py` and can be overridden via environment variables or a `.env` file.

### Feature Flags

| Flag | Default | What it activates |
|------|---------|-------------------|
| `SAFETY_ENABLED` | `true` | Prompt injection detection + rate limiting |
| `INTERSTITIAL_ENABLED` | `true` | Streaming status messages before slow operations |
| `AUTH_ENABLED` | `false` | Token-based access control |
| `TOOLS_ENABLED` | `false` | Backend tool call loop (SearXNG + weather) |
| `SEMANTIC_V2_ENABLED` | `false` | fastembed embedding-first routing (replaces regex as primary signal) |
| `RERANKER_ENABLED` | `false` | Cross-encoder reranker for close-call candidates |
| `LLM_CLASSIFIER_ENABLED` | `false` | LLM rescue for LOW/MEDIUM band |
| `HALLUCINATION_GUARD_ENABLED` | `false` | Uncertainty detection → SearXNG RAG fallback |
| `MATH_SOLVER_ENABLED` | `false` | Symbolic math via SymPy (arithmetic eval is always on) |
| `SEMANTIC_ENABLED` | `false` | Legacy fastembed v1, MEDIUM band only |
| `SHADOW_ROUTER_ENABLED` | `false` | Shadow classify() for disagreement logging |
| `DEBUG_ROUTING` | `false` | Full prompt trace at DEBUG level |
| `LEARNED_ROUTER_ENABLED` | `false` | Learned router (`config/router_model.npz`) |
| `FINETUNED_ROUTER_ENABLED` | `false` | Fine-tuned two-head router (`models/router-ft`) |
| `TASK_ROUTES_ENABLED` | `false` | Task routes plus a separate live-info need |
| `TOOLS_V2_ENABLED` | `false` | Tools via the tool service; takes over from `TOOLS_ENABLED` |
| `CODE_SOLVE_ENABLED` | `false` | Solve hard maths by running a program in the sandbox; needs `TOOLS_V2_ENABLED` |
| `CHECK_ENABLED` | `false` | Answer checks |
| `DASHBOARD_ENABLED` | `false` | Dev dashboard; traces keep full query text |

### Key Settings

| Setting | Default | Description |
|---------|---------|-------------|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Upstream Ollama instance |
| `KRISHNA_HOST` / `KRISHNA_PORT` | `0.0.0.0` / `11435` | Bind address and port |
| `MODEL_*` | (see Routes table) | Per-route model assignments |
| `CONFIDENCE_HIGH` / `CONFIDENCE_MEDIUM` | `0.40` / `0.20` | Routing confidence thresholds |
| `CONTEXT_WINDOW_STANDARD` / `EXTENDED` | `10` / `20` | Max messages sent to Ollama per memory mode |
| `CONTEXT_CHARS_STANDARD` / `EXTENDED` / `OFF` | `3000` / `6000` / `1500` | Character budgets after message-count trim |
| `CIRCUIT_BREAKER_THRESHOLD` | `5` | Consecutive failures before tripping |
| `CIRCUIT_BREAKER_RESET_SECONDS` | `60` | Seconds before half-open probe |
| `TIMEOUT_*` | `30`–`180` | Per-route inference timeouts in seconds |
| `TOOL_CACHE_TTL_SECONDS` | `300` | Tool result cache TTL |
| `SEARXNG_BASE_URL` | `http://localhost:8088` | SearXNG instance for web search |
| `MODEL_SELECTION` | `pinned` | `pinned` or `registry` |
| `TOOL_SERVICE_URL` | `http://localhost:11436` | Tool service address (v2) |
| `TOOL_MODE` | `auto` | `auto`, `native` or `resolve` |
| `LIVE_THRESHOLD` | `0.4` | Probability that flags a live-info need |
| `TRACE_LOG_PATH` | empty (off) | NDJSON trace history file |

## Running Locally

**Prerequisites:** [uv](https://docs.astral.sh/uv/) (installs Python 3.11 automatically), a running Ollama instance.

```bash
# Install dependencies (creates .venv from uv.lock)
uv sync --no-dev

# Start the server
uv run uvicorn main:app --host 0.0.0.0 --port 11435 --reload
```

Point your Ollama client or Open WebUI at `http://localhost:11435`.

### Hardware profiles (laptops and dev machines)

Profiles in `profiles/` swap the whole model set and flags for a machine. Select one with `KRISHNA_PROFILE`; the Docker deployment doesn't set it and is unaffected.

```bash
uv run python -m devtools.hardware                          # suggests a profile for this machine
uv run python -m devtools.models --profile laptop-cpu --pull   # pull that profile's models (checks disk first)
uv run python -m devtools.models --profile laptop-cpu --bench  # tok/s, load time, GPU offload
KRISHNA_PROFILE=laptop-cpu uv run uvicorn main:app --port 11435
uv run python -m devtools.chat                              # terminal chat; shows route/model per reply
uv run python -m devtools.route "explain monads"            # inspect a routing decision (no models needed)
```

## Running With Docker Compose

**Prerequisites:** Docker, Docker Compose, an Ollama instance reachable at `OLLAMA_BASE_URL`, an external Docker network named `krishna-net`.

```bash
# Create the network (once)
docker network create krishna-net

# Copy and edit environment overrides
cp .env.example .env
# Generate tokens: python3 -c "import secrets; print(secrets.token_hex(32))"

# Start the service
docker compose up -d --build
```

The container binds to `127.0.0.1:11435`. The Dockerfile pre-downloads fastembed models (bge-small-en-v1.5 and ms-marco-MiniLM-L-6-v2) during build for fast startup.

## Open WebUI Integration

Change the Ollama connection URL in Open WebUI from the direct Ollama endpoint to Krishna Runtime:

```
http://localhost:11434  →  http://localhost:11435
```

`/api/tags` is passed through, so the model list populates normally. Configure the title-generation prompt template to start with `<<KRISHNA:TITLE>>` to enable optimized title routing.

## Deployment

Krishna Runtime is designed to run as a Docker container alongside Ollama. See `docker-compose.yml` for a reference setup. The container binds to `127.0.0.1:11435` by default.

**CI/CD:** The included GitHub Actions workflows run tests on push and routing accuracy evals on pull requests.

## Observability

```bash
# Health — Krishna, Ollama connectivity, circuit breaker status
curl http://localhost:11435/api/krishna/health

# Stats — route counts, confidence bands, latency, runner-up analysis
curl http://localhost:11435/api/krishna/stats

# Debug — last N routing traces from in-memory ring buffer
curl http://localhost:11435/api/krishna/debug?n=20

# Tools — registered tools and execution metrics
curl http://localhost:11435/api/krishna/tools

# Config — route definitions, enabled features, thresholds
curl http://localhost:11435/api/krishna/config

# Models — installed models and each route's pick
curl http://localhost:11435/api/krishna/models
```

Inference responses include `X-Krishna-Route`, `X-Krishna-Band`, `X-Krishna-Model`, `X-Krishna-Confidence`, and `X-Krishna-Method` headers. Every response carries `X-Request-Id`.

### Dev dashboard

With `DASHBOARD_ENABLED=true` (on in the `laptop-cpu` and `gpu-8gb` profiles), open `http://localhost:11435/api/krishna/dashboard`. It shows service health, latency and token speed, route mix, tool calls and a live request feed with full traces, plus an architecture page. Traces keep the full query text while it's on, so leave it off where privacy matters.

## Middleware

| Middleware | Purpose |
|-----------|---------|
| **RequestIdMiddleware** | Sets `X-Request-Id`, reusing the client's value if sent |
| **ErrorEnvelopeMiddleware** | Catches unhandled exceptions, returns structured JSON errors without leaking Python tracebacks |
| **AuthMiddleware** | Two-tier token auth (user + admin) with constant-time comparison |
| **ResponseMetadataMiddleware** | Injects `X-Krishna-*` headers into inference responses |

## Development

```bash
# Install dev dependencies
uv sync

# Run the full test suite
uv run pytest

# Run a specific test file
uv run pytest tests/test_router_intents.py -v

# Run with coverage
uv run pytest --cov=. --cov-report=term-missing

# Run the routing corpus (integration-level)
uv run pytest tests/routing_corpus/ -v

# Run the routing accuracy eval
uv run pytest tests/eval/ -v
```

## Project Layout

```
check/           Answer checks (arithmetic, code)
config/          Runtime settings, prototype phrases, model registry, tool policy
dashboard/       Dev dashboard
data/router/     Router training data
devtools/        Dev-only CLIs (routing, models, labelling, training, evals)
middleware/      Auth, error envelope, response metadata headers
profiles/        Hardware profiles
pipeline/        Execution stages, transport, circuit breaker, fallback,
                 hallucination guard, math solver, interstitials, context trimming
router/          Classification pipeline — preprocess, locks, structure,
                 semantic, intents, domains, context, conflicts, confidence,
                 learned and fine-tuned routers, reranker, LLM classifier,
                 live-info need, planner, trace
routes/          Route definitions and registry (single source of truth)
safety/          Prompt injection detection and rate limiting
tools/           Legacy tool registry, executor, cache, built-in tools (web_search, get_weather)
tool-service/    Separate tool service (HTTP + MCP)
tests/           Unit, integration, routing corpus, and eval coverage
main.py          FastAPI entrypoint
```
