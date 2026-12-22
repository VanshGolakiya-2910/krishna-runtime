"""Task routes + live-info need (phase 5.5, behind TASK_ROUTES_ENABLED).

With tools v2, "needs current information" is not a kind of task: "who won the final and
what was the score?" is a GENERAL question that needs a web search, and "use the newest
pandas feature" is CODING that needs one. So routing has two independent outputs:

    task:  GENERAL | CODING | MATH | CREATIVE | REASONING   → prompt, model, temperature
    live:  None | "web" | "weather"                         → which live tools are offered

The router reports the *need*; the tool policy (config/tool_policy.yaml, `live:`) and the
tool service decide which tool runs with which arguments.

Until a model is trained with both heads, both are derived from the 7-way classifier:
SEARCH and WEATHER probability mass folds into GENERAL for the task, and their sum (≥
LIVE_THRESHOLD) flags the need. The threshold is the lowest with dev precision ≥ 0.9 (0.4):
a missed live need gives a confidently made-up answer; a false one costs one extra search.

Measured 2026-12-22 with the current learned router: task accuracy test 93.8% → 96.1%,
probes 70.7% → 80.5%. Live need on test: recall 1.00; precision 0.91 at 0.5 (see the eval
report for the shipped threshold).
"""
from __future__ import annotations

LIVE_ROUTES = {"SEARCH": "web", "WEATHER": "weather"}
TASK_ROUTES = ("GENERAL", "CODING", "MATH", "CREATIVE", "REASONING")


def fold_probs(probs: dict[str, float], threshold: float) -> tuple[dict[str, float], str | None, float]:
    """7-way probabilities → (task probabilities, live kind or None, live probability)."""
    task = {r: p for r, p in probs.items() if r not in LIVE_ROUTES}
    live_p = sum(probs.get(r, 0.0) for r in LIVE_ROUTES)
    task["GENERAL"] = task.get("GENERAL", 0.0) + live_p
    live = None
    if live_p >= threshold:
        live = LIVE_ROUTES[max(LIVE_ROUTES, key=lambda r: probs.get(r, 0.0))]
    return task, live, round(live_p, 4)


def fold_route(route: str) -> tuple[str, str | None]:
    """A hard decision from a non-probabilistic stage (lock, regex, reranker, LLM)."""
    if route in LIVE_ROUTES:
        return "GENERAL", LIVE_ROUTES[route]
    return route, None
