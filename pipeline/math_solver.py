"""
Krishna Runtime — deterministic math solver (Phase 4)
Handles arithmetic and symbolic math without invoking the LLM.
Falls through (returns None) if the query cannot be solved deterministically.

Arithmetic eval is always available (stdlib only).
Symbolic math requires: pip install sympy, then MATH_SOLVER_ENABLED=true in .env
"""
from __future__ import annotations

import ast
import logging
import operator
import re
from typing import Optional

log = logging.getLogger("krishna.math_solver")

# ── Safe arithmetic evaluator (stdlib only) ───────────────────────────────────

_SAFE_OPS = {
    ast.Add:      operator.add,
    ast.Sub:      operator.sub,
    ast.Mult:     operator.mul,
    ast.Div:      operator.truediv,
    ast.Pow:      operator.pow,
    ast.Mod:      operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub:     operator.neg,
    ast.UAdd:     operator.pos,
}


def _ast_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp):
        left  = _ast_eval(node.left)
        right = _ast_eval(node.right)
        if isinstance(node.op, ast.Pow):
            if right > 1000 or left > 1e15:
                raise ValueError("exponent too large")
        fn = _SAFE_OPS.get(type(node.op))
        if fn is None:
            raise ValueError(f"unsupported op: {type(node.op)}")
        return fn(left, right)
    if isinstance(node, ast.UnaryOp):
        operand = _ast_eval(node.operand)
        fn = _SAFE_OPS.get(type(node.op))
        if fn is None:
            raise ValueError(f"unsupported op: {type(node.op)}")
        return fn(operand)
    raise ValueError(f"unsupported node: {type(node).__name__}")


def _format_number(val: float) -> str:
    if val == int(val) and abs(val) < 1e15:
        return str(int(val))
    if 1 <= abs(val) < 1e9:
        return f"{round(val, 6):.15g}"   # .6g would round 5846.375 to 5846.38
    return f"{val:.6g}"


def _eval_expr(expr: str) -> Optional[str]:
    expr = expr.strip()
    expr = expr.replace("^", "**")
    expr = expr.replace("×", "*").replace("÷", "/")
    expr = expr.replace(",", "")   # strip thousands separators: "1,000"
    try:
        tree   = ast.parse(expr, mode="eval")
        return _format_number(_ast_eval(tree.body))
    except Exception:
        return None


# ── Natural language extraction for arithmetic ────────────────────────────────

_WHAT_IS = re.compile(
    r"^\s*(?:what\s+is|calculate|compute|evaluate|find)\s+(.+?)[\?\.]?\s*$",
    re.IGNORECASE,
)
_PERCENT_OF = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(?:%|percent(?:\s+of)?)\s+of\s+(\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)
_BARE_ARITH = re.compile(r"^[\d\s\+\-\*\/\^\(\)\.\%\×\÷,]+$")
_WORD_OPS = (
    (re.compile(r"\bplus\b", re.IGNORECASE), "+"),
    (re.compile(r"\bminus\b", re.IGNORECASE), "-"),
    (re.compile(r"\b(?:times|multiplied\s+by)\b", re.IGNORECASE), "*"),
    (re.compile(r"\bdivided\s+by\b", re.IGNORECASE), "/"),
)
_MORE_MATHS = re.compile(
    r"[\d+*/^×÷%]|\b(?:plus|minus|times|multiplied|divided|squared|cubed)\b", re.IGNORECASE
)


def _has_more_maths(q: str, m: re.Match) -> bool:
    """True if the text around a match holds more maths, so the match alone isn't the answer."""
    return bool(_MORE_MATHS.search(q[:m.start()] + " " + q[m.end():]))


def _try_percentage(q: str, m: re.Match) -> Optional[str]:
    """"15% of 847", alone, in a sentence, or as part of a larger expression."""
    if not _has_more_maths(q, m):
        return _eval_expr(f"{m.group(1)} / 100 * {m.group(2)}")

    lead = _WHAT_IS.match(q)
    expr = (lead.group(1) if lead else q).rstrip("?. ")
    expr = _PERCENT_OF.sub(r"(\1 / 100 * \2)", expr)
    for pattern, op in _WORD_OPS:
        expr = pattern.sub(op, expr)
    # A % or power right after the base ("10% of 50%", "20% of 50^2") applies to the base only
    if not _BARE_ARITH.match(expr) or re.search(r"\)\s*(?:%|\^|\*\*)", expr):
        return None
    return _eval_expr(expr)


def try_arithmetic(query: str) -> Optional[str]:
    """
    Try to solve as pure arithmetic. Returns answer string or None.
    This function is pure stdlib — no external dependencies.
    """
    q = query.strip()

    # Percentage: "15% of 847" or "15 percent of 847"
    m = _PERCENT_OF.search(q)
    if m:
        return _try_percentage(q, m)

    # "what is X" / "calculate X" / "compute X"
    m = _WHAT_IS.match(q)
    if m:
        return _eval_expr(m.group(1))

    # Bare arithmetic expression
    if _BARE_ARITH.match(q):
        return _eval_expr(q)

    return None


# ── Sympy symbolic solver (optional) ─────────────────────────────────────────

_sympy_ok = False

_BLOCKED_TOKENS = (
    "__", "import", "exec", "eval", "open", "os.", "sys.",
    "getattr", "setattr", "delattr", "globals", "locals",
    "compile", "breakpoint", "classmethod", "staticmethod",
)


def _safe_sympify(expr_str: str, local_dict: dict | None = None):
    """Sandboxed wrapper around sympy.parse_expr — rejects dangerous inputs."""
    for token in _BLOCKED_TOKENS:
        if token in expr_str:
            raise ValueError(f"blocked token in expression: {token!r}")

    from sympy.parsing.sympy_parser import convert_xor, implicit_multiplication_application, parse_expr, standard_transformations
    transformations = standard_transformations + (convert_xor, implicit_multiplication_application)
    return parse_expr(
        expr_str,
        local_dict=local_dict or {},
        transformations=transformations,
    )


def warmup() -> bool:
    """Try to import sympy. Returns True if available."""
    global _sympy_ok
    try:
        import sympy  # noqa: F401
        _sympy_ok = True
        log.info("math solver: sympy available")
        return True
    except ImportError:
        log.info("math solver: sympy not installed — arithmetic only. Run: pip install sympy")
        return False


_SOLVE_PAT = re.compile(
    r"\bsolve\b(.+?)\bfor\s+([a-z])\b",
    re.IGNORECASE | re.DOTALL,
)
_DIFF_PAT = re.compile(
    r"\b(?:derivative|differentiate|diff)\b(?:.{0,20}?\bof\b)?\s*(.+?)(?:\?|$)",
    re.IGNORECASE | re.DOTALL,
)
_INTEGRATE_PAT = re.compile(
    r"\b(?:integral|integrate)\b(?:.{0,20}?\bof\b)?\s*(.+?)(?:\?|$)",
    re.IGNORECASE | re.DOTALL,
)
_FACTORIAL_PAT = re.compile(r"\bfactorial\s+(?:of\s+)?(\d+)\b", re.IGNORECASE)
_SQRT_PAT      = re.compile(r"\bsquare\s+root\s+(?:of\s+)?(\d+(?:\.\d+)?)\b", re.IGNORECASE)


def _try_sympy(query: str) -> Optional[str]:
    if not _sympy_ok:
        return None

    import sympy  # type: ignore

    q = query.strip()

    m = _FACTORIAL_PAT.search(q)
    if m:
        n = int(m.group(1))
        if n > 1000 or _has_more_maths(q, m):
            return None
        return str(sympy.factorial(n))

    m = _SQRT_PAT.search(q)
    if m:
        if _has_more_maths(q, m):
            return None
        try:
            val = _safe_sympify(m.group(1))
            return str(sympy.sqrt(val))
        except Exception:
            return None

    m = _DIFF_PAT.search(q)
    if m:
        expr_str = m.group(1).strip().rstrip("?. ")
        try:
            x    = sympy.Symbol("x")
            expr = _safe_sympify(expr_str, {"x": x})
            if expr.free_symbols != {x}:   # another variable, or words read as symbols
                return None
            res  = sympy.diff(expr, x)
            return f"d/dx({expr}) = {res}"
        except Exception:
            return None

    m = _INTEGRATE_PAT.search(q)
    if m:
        expr_str = m.group(1).strip().rstrip("?. ")
        try:
            x    = sympy.Symbol("x")
            expr = _safe_sympify(expr_str, {"x": x})
            if expr.free_symbols != {x}:   # another variable, or words read as symbols
                return None
            res  = sympy.integrate(expr, x)
            return f"∫{expr} dx = {res} + C"
        except Exception:
            return None

    m = _SOLVE_PAT.search(q)
    if m:
        eq_str  = m.group(1).strip()
        var_str = m.group(2).strip().lower()
        try:
            var = sympy.Symbol(var_str)
            locs = {var_str: var}
            if "=" in eq_str:
                lhs, rhs = eq_str.split("=", 1)
                eq = sympy.Eq(_safe_sympify(lhs, locs),
                              _safe_sympify(rhs, locs))
            else:
                eq = _safe_sympify(eq_str, locs)
            solutions = sympy.solve(eq, var)
            if not solutions:
                return None
            if len(solutions) == 1:
                return f"{var_str} = {solutions[0]}"
            return f"{var_str} ∈ {{{', '.join(str(s) for s in solutions)}}}"
        except Exception:
            return None

    return None


# ── Public interface ──────────────────────────────────────────────────────────

def try_solve(body: dict, endpoint: str):
    """
    Attempt to answer a MATH query deterministically.
    Returns a FastAPI response if solved, None if the LLM should handle it.
    """
    from pipeline.helpers import get_last_user_text, make_ollama_response

    query = get_last_user_text(body).strip()
    if not query:
        return None

    answer = try_arithmetic(query)
    method = "eval"

    if answer is None:
        answer = _try_sympy(query)
        method = "sympy"

    if answer is None:
        return None

    model  = body.get("model", "krishna-math")
    stream = body.get("stream", True)

    log.info("math solver: [%s] %s → %s", method, query[:60], answer[:80])
    return make_ollama_response(model, answer, endpoint, stream)
