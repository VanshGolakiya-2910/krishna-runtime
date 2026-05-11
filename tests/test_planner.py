from router.planner import ExecutionPlan, build_plan


def test_build_plan_sets_route_specific_fields_for_creative():
    plan = build_plan(
        route="CREATIVE",
        confidence=0.62,
        band="HIGH",
        method="deterministic",
        model="qwen3:4b",
        scores={"intent": {"CREATIVE": 1.0}},
    )

    assert isinstance(plan, ExecutionPlan)
    assert plan.route == "CREATIVE"
    assert plan.temperature == 0.9
    assert plan.memory_mode == "extended"
    assert plan.confidence_band == "HIGH"
    assert plan.system_prompt is not None
    assert "creative" in plan.system_prompt.lower()
    assert plan.think is False


def test_build_plan_search_has_none_prompt_and_correct_fields():
    # SEARCH now on llama3.2:1b — think option not honored, must be omitted
    plan = build_plan(
        route="SEARCH",
        confidence=0.33,
        band="MEDIUM",
        method="deterministic",
        model="llama3.2:1b",
        scores={},
    )

    assert plan.system_prompt is None
    assert plan.temperature == 0.3
    assert plan.memory_mode == "off"
    assert plan.think is None


def test_build_plan_reasoning_high_uses_advanced_system_prompt():
    plan = build_plan(
        route="REASONING",
        confidence=0.75,
        band="HIGH",
        method="deterministic",
        model="qwen3:8b",
        scores={},
    )

    assert plan.route == "REASONING"
    assert plan.temperature == 0.4
    assert plan.memory_mode == "extended"
    assert plan.system_prompt is not None
    assert plan.think is True


def test_build_plan_general_system_prompt():
    plan = build_plan(
        route="GENERAL",
        confidence=0.15,
        band="LOW",
        method="deterministic",
        model="llama3.2:3b",
        scores={},
    )

    assert plan.system_prompt == "You are a helpful assistant."
    assert plan.temperature == 0.7
    assert plan.memory_mode == "standard"
    assert plan.think is None


def test_build_plan_general_high_still_omits_think():
    # Single model for GENERAL across all bands now — no think split
    plan = build_plan(
        route="GENERAL",
        confidence=0.55,
        band="HIGH",
        method="deterministic",
        model="llama3.2:3b",
        scores={},
    )
    assert plan.think is None


def test_build_plan_reasoning_medium_enables_think():
    # qwen3:4b for basic reasoning — thinking is the point of the route
    plan = build_plan(
        route="REASONING",
        confidence=0.28,
        band="MEDIUM",
        method="deterministic",
        model="qwen3:4b",
        scores={},
    )
    assert plan.think is True


def test_build_plan_coding_omits_think():
    plan = build_plan(
        route="CODING",
        confidence=0.6,
        band="HIGH",
        method="deterministic",
        model="qwen2.5-coder:3b",
        scores={},
    )
    assert plan.think is None


def test_build_plan_math_omits_think():
    plan = build_plan(
        route="MATH",
        confidence=1.0,
        band="LOCK",
        method="lock",
        model="qwen2-math:1.5b",
        scores={},
    )
    assert plan.think is None


def test_build_plan_weather_omits_think():
    plan = build_plan(
        route="WEATHER",
        confidence=0.9,
        band="HIGH",
        method="deterministic",
        model="llama3.2:1b",
        scores={},
    )
    assert plan.think is None
