# Krishna Tool Service

Runs tools for Krishna Runtime (and any other caller) over HTTP. It is **independent of the router**: no imports either way, its own `pyproject.toml`, its own tests. Krishna decides *which tools a model is offered* (`config/tool_policy.yaml`); the model decides *whether to call them*; this service *runs them*.

```
Krishna :11435 ──HTTP──▶ Tool service :11436 ──▶ SearXNG · web pages · Docker sandbox · wttr.in
```

## API

| Endpoint | |
|---|---|
| `GET /health` | status + tool names (no auth) |
| `GET /tools[?names=a,b]` | Ollama/OpenAI function schemas, ready to send as `tools` |
| `POST /execute` | `{"name", "arguments", "caller"}` → result (below) |
| `GET /openapi.json` · `/docs` | OpenAPI — Open WebUI can register this as a tool server |

Every tool returns the same shape. Errors are messages a model can act on, never stack traces:

```json
{"ok": true, "tool": "web_search", "content": "model-ready text, trimmed to budget",
 "sources": [{"n": 1, "title": "...", "url": "...", "date": "..."}],
 "truncated": false, "error": null, "latency_ms": 840, "data": null}
```

## Tools

| Tool | What it does | Safety |
|---|---|---|
| `web_search` | SearXNG → fetches the top 4 pages in parallel → main-text extraction (trafilatura) → BM25-ranks passages against the query → best passages with `[n]` citations + dated source list, ≤ 6000 chars | page fetches go through the SSRF guard; chat-template tokens stripped; reference-list boilerplate dropped |
| `fetch_url` | one page's main text, optionally ordered by relevance to a `question` | **SSRF guard** (below) |
| `calculator` | exact arithmetic, solve/simplify/differentiate/integrate (sympy), unit conversion (pint). Accepts model-style maths: `3x+7=22`, `x^2`, `2(x+1)` | AST allowlist before sympy (no attributes, strings, lambdas, dunders); exponent/factorial/size caps; runs in a worker process that's **killed after 8 s** |
| `run_python` | runs a Python program, returns stdout/stderr/exit code. numpy, pandas, sympy installed | fresh Docker container per run (below) |
| `get_weather` | current conditions / 2-day forecast (wttr.in) | fixed host, location allowlist regex |
| `datetime` | now in any timezone, conversion, date differences/arithmetic | — |

### SSRF guard (`netguard.py`)
This machine can reach Ollama, Docker networks, the router's admin API and the LAN, so a model-supplied URL must never reach them. http/https only, no credentials in URLs; the hostname is resolved and refused if **any** address is non-public (loopback, private, link-local/metadata, CGNAT, mapped IPv6…); the actual connected peer address is checked again (DNS rebinding); every redirect hop is re-checked; size, time and content-type limits.

### Code sandbox (`tools/sandbox.py`, `sandbox/Dockerfile`)
Code is written by a model that may have read attacker-controlled pages, so it's treated as hostile. Each run: `--network none`, `--read-only` root + 64 MB tmpfs, **no host mounts**, `--cap-drop ALL`, `no-new-privileges`, user `nobody`, 256 MB memory (no swap), 1 CPU, 64 pids, 20 s wall clock, output capped at 1 MB (container killed on flood). Code goes in on stdin. Red-teamed: network, Ollama, host filesystem, root writes, fork bomb, memory bomb, infinite loop, output flood, Docker socket — all contained, no containers left behind.

> The service needs Docker access to start containers, which is root-equivalent. Run it on a trusted host, bound to localhost / the Docker network, with `TOOLS_AUTH_TOKEN` set if anything else can reach it. Never mount the Docker socket into a container that runs untrusted code. Add gVisor (`--runtime runsc`) if other people ever get access.

## Run it (dev)

```bash
cd tool-service
uv sync
docker build -t krishna-sandbox:latest sandbox/          # once, for run_python (~525 MB)
docker compose -f dev/docker-compose.yml up -d           # local SearXNG on 127.0.0.1:8088
uv run uvicorn tool_service.app:app --port 11436
uv run pytest                                            # 48 tests; sandbox test skips without the image
```

Then run Krishna with a dev profile (`laptop-cpu` / `gpu-8gb` set `TOOLS_V2_ENABLED=true`). If the service is down, Krishna answers without tools.

Settings are env vars with the `TOOLS_` prefix (`tool_service/config.py`): `TOOLS_AUTH_TOKEN`, `TOOLS_SEARXNG_BASE_URL`, `TOOLS_SANDBOX_TIMEOUT_S`, `TOOLS_SANDBOX_MEMORY`, `TOOLS_SEARCH_FETCH_PAGES`, …

## Adding a tool

One file in `tool_service/tools/`: a pydantic args model (its fields + descriptions *are* the schema the model sees) and an async function decorated with `@tool(name, description, Args, timeout_s=...)` returning `ToolResult`. Raise `ToolError("message for the model")` for expected failures. Import it in `tools/__init__.py`, add tests, then offer it to routes in Krishna's `config/tool_policy.yaml`.

## Not done yet
- **MCP endpoint** (Streamable HTTP) so agents and other clients can mount the tools natively.
- **Mode A (`/resolve`)** — pre-resolving tools for models that can't call them (the CPU deploy's 1–3B models).
- Warm sandbox pool (each run currently pays ~0.2 s container start).
- A tool-calling eval corpus (right tool? right args? did it help?).
