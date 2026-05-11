from __future__ import annotations

import pytest

from router.router import classify
from tests.data.routing_prompts import ADVERSARIAL_CASES
from tests.helpers import build_chat_body


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ADVERSARIAL_CASES, ids=lambda case: case["id"])
async def test_adversarial_routing_cases(case):
    plan = await classify(build_chat_body(case["prompt"], stream=False))

    if case.get("xfail") and plan.route != case["route"]:
        pytest.xfail(case["xfail"])
    assert plan.route == case["route"], case.get("notes", "")
