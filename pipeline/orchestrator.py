"""
Krishna Runtime — pipeline orchestrator (Phase 2)
Stage walker that replaces the inline if/elif chain.
"""
import httpx
from fastapi import Request
from fastapi.responses import StreamingResponse, JSONResponse

from router.planner import ExecutionPlan
from pipeline.stages import STAGES
from pipeline.helpers import get_last_user_text, make_ollama_response  # noqa: F401 — re-export for tests


async def run_pipeline(
    request:  Request,
    body:     dict,
    ollama:   httpx.AsyncClient,
    endpoint: str,
) -> StreamingResponse | JSONResponse:
    """Full Krishna pipeline — stages run in order."""
    plan: ExecutionPlan | None = None
    ctx = {"request": request, "ollama": ollama, "endpoint": endpoint}

    for stage in STAGES:
        if not stage.applies(body, plan):
            continue
        result = await stage.run(body, plan, ctx)
        if isinstance(result, (StreamingResponse, JSONResponse)):
            return result
        if isinstance(result, ExecutionPlan):
            plan = result
            request = ctx.get("request")
            if request is not None:
                request.state.krishna_plan = plan

    raise RuntimeError("pipeline completed without producing a response")
