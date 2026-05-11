"""Verify that route policy derives from RouteDefinition, not hardcoded dicts."""


def test_routes_tuple_matches_registry():
    from routes import ROUTES
    from routes.registry import RouteRegistry
    assert set(ROUTES) == set(RouteRegistry.names())


def test_fallback_chain_respects_definition():
    from pipeline.fallback import get_available_model
    model = get_available_model("GENERAL", "llama3.2:3b")
    assert model is not None


def test_timeout_reads_from_definition():
    from pipeline.timeout import get_timeout
    from routes.registry import RouteRegistry
    defn = RouteRegistry.get("GENERAL")
    tc = get_timeout("GENERAL")
    assert tc.inference == defn.timeout_seconds


def test_guard_reads_from_definition():
    from pipeline.hallucination_guard import should_guard
    from config.settings import settings
    original = settings.HALLUCINATION_GUARD_ENABLED
    settings.HALLUCINATION_GUARD_ENABLED = True
    try:
        assert should_guard("GENERAL") is True
        assert should_guard("CODING") is False
        assert should_guard("REASONING") is True
    finally:
        settings.HALLUCINATION_GUARD_ENABLED = original


def test_no_hardcoded_route_dicts_remain():
    import ast
    import pathlib

    for filename, forbidden in [
        ("pipeline/fallback.py", "FALLBACK_CHAINS"),
        ("pipeline/timeout.py", "_DEFAULTS"),
        ("pipeline/hallucination_guard.py", "_GUARDED_ROUTES"),
    ]:
        source = pathlib.Path(filename).read_text()
        tree = ast.parse(source)
        names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        assert forbidden not in names, f"{forbidden} still exists in {filename}"
