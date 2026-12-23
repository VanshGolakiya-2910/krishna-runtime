from __future__ import annotations

import json
import sys
import types

import pytest
from fastapi.responses import JSONResponse, StreamingResponse

from pipeline import math_solver
from tests.helpers import collect_streaming_body, parse_ndjson_bytes


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("2 + 2", "4"),
        ("2 ^ 3", "8"),
        ("12 × 3", "36"),
        ("9 ÷ 4", "2.25"),
        ("1,200 + 50", "1250"),
        ("5 // 2", "2"),
        ("5 % 2", "1"),
        ("-3 + 8", "5"),
    ],
)
def test_eval_expr_handles_supported_arithmetic(expr, expected):
    assert math_solver._eval_expr(expr) == expected


@pytest.mark.parametrize("expr", ["__import__('os').system('whoami')", "[1, 2, 3]", "x + 1"])
def test_eval_expr_rejects_unsafe_nodes(expr):
    assert math_solver._eval_expr(expr) is None


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("1 / 0", None),
        ("2 < 3", None),
        ("1 and 2", None),
        ("--5", "5"),
        ("0.3333333 + 0.3333333", "0.666667"),
    ],
)
def test_eval_expr_edge_cases(expr, expected):
    assert math_solver._eval_expr(expr) == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("what is 18% of 2350", "423"),
        ("calculate 4 * (5 + 1)", "24"),
        ("compute 12^2", "144"),
        ("evaluate 6 / 4", "1.5"),
        ("15 percent of 80", "12"),
        ("7 * 8", "56"),
        ("what is 12.5% of 1,200", "150"),
        ("hi, 15% of 80 please", "12"),
    ],
)
def test_try_arithmetic_extracts_human_phrasings(query, expected):
    assert math_solver.try_arithmetic(query) == expected


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("37.5% of 2489 plus 17^3", "5846.375"),
        ("what is 37.5% of 2489 + 17^3?", "5846.375"),
        ("what is 100 + 10% of 50", "105"),
        ("10% of 50 plus 20% of 100", "25"),
        ("200 minus 15 percent of 80", "188"),
        # Can't be read as one expression: None, never a partial answer
        ("10% of 50% of 200", None),
        ("20% of 50^2", None),
        ("18% of 2350 plus tax", None),
        ("a shirt costs $80 and is 20% of 400 dollars off, how much?", None),
    ],
)
def test_try_arithmetic_percentage_in_larger_expression(query, expected):
    assert math_solver.try_arithmetic(query) == expected


@pytest.mark.parametrize(
    "query",
    [
        "find the bug in this code",
        "solve the mystery",
        "evaluate this proposal",
    ],
)
def test_try_arithmetic_ignores_non_math_queries(query):
    assert math_solver.try_arithmetic(query) is None


def test_warmup_returns_false_without_sympy(monkeypatch):
    real_import = __import__

    def fake_import(name, *args, **kwargs):
        if name == "sympy":
            raise ImportError("sympy")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(math_solver, "_sympy_ok", False)
    monkeypatch.setattr("builtins.__import__", fake_import)

    assert math_solver.warmup() is False


def test_warmup_returns_true_with_sympy(monkeypatch):
    real_import = __import__
    monkeypatch.setattr(math_solver, "_sympy_ok", False)
    monkeypatch.setitem(sys.modules, "sympy", types.SimpleNamespace())

    def fake_import(name, *args, **kwargs):
        if name == "sympy":
            return sys.modules["sympy"]
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", fake_import)

    assert math_solver.warmup() is True


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("factorial of 5", "120"),
        ("square root of 9", "3"),
        ("differentiate x**2", "d/dx(x**2) = 2*x"),
        ("differentiate x**2 + 3*x", "d/dx(x**2 + 3*x) = 2*x + 3"),
        ("what is the derivative of x^3?", "d/dx(x**3) = 3*x**2"),
        ("derivative of sin(x)", "d/dx(sin(x)) = cos(x)"),
        ("integral of x", "∫x dx = x**2/2 + C"),
        ("solve 2*x = 10 for x", "x = 5"),
        # Not fully understood: leave it to the model
        ("factorial of 5 plus 1", None),
        ("square root of 9 plus 5", None),
        ("derivative of t^2", None),
        ("what's the diff between 3 and 5", None),
    ],
)
def test_try_sympy_with_real_sympy(monkeypatch, query, expected):
    monkeypatch.setattr(math_solver, "_sympy_ok", True)
    assert math_solver._try_sympy(query) == expected


def test_try_sympy_returns_none_when_disabled(monkeypatch):
    monkeypatch.setattr(math_solver, "_sympy_ok", False)
    assert math_solver._try_sympy("factorial of 5") is None


def test_try_sympy_factorial_rejects_very_large_n(monkeypatch):
    fake_sympy = types.SimpleNamespace(
        factorial=lambda n: n,
        sqrt=lambda val: val,
        Symbol=lambda name: name,
        sympify=lambda expr, locals=None: expr,
        diff=lambda expr, x: expr,
        integrate=lambda expr, x: expr,
        Eq=lambda lhs, rhs: ("Eq", lhs, rhs),
        solve=lambda eq, var: [1],
    )
    monkeypatch.setattr(math_solver, "_sympy_ok", True)
    monkeypatch.setitem(sys.modules, "sympy", fake_sympy)

    assert math_solver._try_sympy("factorial of 1001") is None


def test_try_solve_returns_none_for_empty_query(monkeypatch):
    monkeypatch.setattr(math_solver, "try_arithmetic", lambda query: None)
    body = {"messages": [{"role": "user", "content": []}], "model": "m"}

    assert math_solver.try_solve(body, "/api/chat") is None


@pytest.mark.asyncio
async def test_try_solve_falls_back_to_sympy_when_arithmetic_misses(monkeypatch):
    monkeypatch.setattr(math_solver, "try_arithmetic", lambda query: None)
    monkeypatch.setattr(math_solver, "_try_sympy", lambda query: "x = 5")
    body = {"messages": [{"role": "user", "content": "solve 2*x = 10 for x"}], "model": "math-model", "stream": False}

    response = math_solver.try_solve(body, "/api/generate")

    assert isinstance(response, JSONResponse)
    payload = json.loads(response.body)
    assert payload["response"] == "x = 5"


@pytest.mark.asyncio
async def test_try_solve_chat_non_stream(monkeypatch):
    monkeypatch.setattr(math_solver, "try_arithmetic", lambda query: "42")
    body = {"messages": [{"role": "user", "content": "what is 6*7"}], "model": "math-model", "stream": False}

    response = math_solver.try_solve(body, "/api/chat")

    assert isinstance(response, JSONResponse)
    payload = json.loads(response.body)
    assert payload["message"]["content"] == "42"
    assert payload["model"] == "math-model"


@pytest.mark.parametrize("malicious_input", [
    "__import__('os').system('whoami')",
    "exec('print(1)')",
    "eval('1+1')",
    "open('/etc/passwd')",
    "os.system('ls')",
    "sys.exit()",
    "getattr(int, '__class__')",
])
def test_safe_sympify_blocks_rce_vectors(malicious_input):
    with pytest.raises(ValueError, match="blocked token"):
        math_solver._safe_sympify(malicious_input)


@pytest.mark.asyncio
async def test_try_solve_chat_stream(monkeypatch):
    monkeypatch.setattr(math_solver, "try_arithmetic", lambda query: "42")
    body = {"messages": [{"role": "user", "content": "what is 6*7"}], "model": "math-model", "stream": True}

    response = math_solver.try_solve(body, "/api/chat")

    assert isinstance(response, StreamingResponse)
    events = parse_ndjson_bytes(await collect_streaming_body(response))
    assert events[0]["message"]["content"] == "42"
    assert events[-1]["done"] is True


@pytest.mark.asyncio
async def test_try_solve_generate_stream(monkeypatch):
    monkeypatch.setattr(math_solver, "try_arithmetic", lambda query: "423")
    body = {"messages": [{"role": "user", "content": "18% of 2350"}], "model": "math-model", "stream": True}

    response = math_solver.try_solve(body, "/api/generate")

    assert isinstance(response, StreamingResponse)
    events = parse_ndjson_bytes(await collect_streaming_body(response))
    assert events[0]["response"] == "423"
    assert events[-1]["done"] is True


@pytest.mark.asyncio
async def test_try_solve_generate_non_stream(monkeypatch):
    monkeypatch.setattr(math_solver, "try_arithmetic", lambda query: "99")
    body = {"messages": [{"role": "user", "content": "what is 99"}], "model": "math-model", "stream": False}

    response = math_solver.try_solve(body, "/api/generate")

    assert isinstance(response, JSONResponse)
    payload = json.loads(response.body)
    assert payload["response"] == "99"
