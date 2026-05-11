from __future__ import annotations

import pytest

from router.router import classify
from tests.data.routing_prompts import GENERAL_CASES
from tests.helpers import build_chat_body


@pytest.mark.asyncio
@pytest.mark.parametrize("case", GENERAL_CASES, ids=lambda case: case["id"])
async def test_general_routing_cases(case):
    plan = await classify(build_chat_body(case["prompt"], stream=False))

    assert plan.route == "GENERAL", case.get("notes", "")
    if "band" in case:
        assert plan.confidence_band == case["band"]