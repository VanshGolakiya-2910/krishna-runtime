"""calculator — exact arithmetic, symbolic maths and unit conversion.

Safety: sympy's parser ends in eval(). Every expression is first parsed with Python's
`ast` and rejected unless it contains only numbers, operators, and allowlisted names and
function calls — no attributes, subscripts, strings, lambdas, comprehensions or dunders.
Only then is it handed to sympy, with an explicit namespace.
"""
from __future__ import annotations

import ast
import re
from typing import Literal

from pydantic import BaseModel, Field

from tool_service.contract import ToolError, ToolResult, tool

_FUNCS = {
    "sqrt", "cbrt", "root", "exp", "log", "ln", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
    "sinh", "cosh", "tanh", "abs", "Abs", "floor", "ceiling", "factorial", "binomial", "gcd", "lcm",
    "Min", "Max", "min", "max", "round", "Rational", "pi", "E", "I", "oo", "e",
}
_SYMBOLS = set("abcdfghjklmnpqrstuvwxyz") | {"x", "y", "z", "theta", "alpha", "beta", "n"}
_MAX_LEN = 300
_MAX_POW = 10_000


def _check(expr: str) -> None:
    if len(expr) > _MAX_LEN:
        raise ToolError(f"Expression too long (max {_MAX_LEN} characters).")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        raise ToolError(f"Couldn't parse '{expr}'. Use Python-style maths, e.g. 2**10, sqrt(2), sin(pi/4).")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Load, ast.operator, ast.unaryop,
                             ast.Compare, ast.cmpop, ast.Tuple)):
            continue
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, complex)):
                raise ToolError("Only numbers are allowed as literals.")
            continue
        if isinstance(node, ast.Name):
            if node.id not in _FUNCS and node.id not in _SYMBOLS:
                raise ToolError(f"Unknown name '{node.id}'. Allowed functions: {', '.join(sorted(_FUNCS))}.")
            continue
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in _FUNCS or node.keywords:
                raise ToolError("Only plain calls to allowed maths functions are permitted.")
            continue
        raise ToolError(f"'{type(node).__name__}' isn't allowed in a calculator expression.")
    for node in ast.walk(tree):          # guard against 9**9**9 / factorial(10**6) blowups
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exp = node.right
            if isinstance(exp, ast.UnaryOp) and isinstance(exp.op, (ast.USub, ast.UAdd)):
                exp = exp.operand
            if isinstance(exp, ast.Constant):
                if abs(exp.value) > _MAX_POW:
                    raise ToolError(f"Exponent too large (max {_MAX_POW}).")
            elif any(isinstance(n, ast.BinOp) and isinstance(n.op, ast.Pow) for n in ast.walk(node.right)):
                raise ToolError("Nested exponents (a**b**c) aren't allowed.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("factorial", "binomial"):
            for a in node.args:
                if not (isinstance(a, ast.Constant) and isinstance(a.value, int) and 0 <= a.value <= 5000):
                    raise ToolError("factorial/binomial need a whole number between 0 and 5000.")
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and abs(node.value) > 10**60:
            raise ToolError("Number too large.")


def _sympy(expr: str):
    import sympy
    from sympy.parsing.sympy_parser import parse_expr

    _check(expr)
    ns = {name: getattr(sympy, name) for name in _FUNCS if hasattr(sympy, name)}
    ns.update({"ln": sympy.log, "abs": sympy.Abs, "min": sympy.Min, "max": sympy.Max, "e": sympy.E,
               "cbrt": sympy.cbrt, "round": lambda v, d=0: sympy.Float(round(float(v), int(d)))})
    ns.update({s: sympy.Symbol(s) for s in _SYMBOLS})
    return parse_expr(expr, local_dict=ns, global_dict={"__builtins__": {}, "Integer": sympy.Integer,
                                                           "Float": sympy.Float, "Rational": sympy.Rational,
                                                           "Symbol": sympy.Symbol}, evaluate=True)


def _fmt(v) -> str:
    import sympy
    if v.is_number:
        exact = sympy.nsimplify(v) if v.is_Float else v
        approx = sympy.N(v, 15)
        if exact.is_Integer:
            return str(exact)
        s = str(exact)
        return f"{s} ≈ {approx}" if s != str(approx) else str(approx)
    return str(sympy.simplify(v))


_IMPLICIT = re.compile(r"(\d)(?!e[+-]?\d)([a-zA-Z(])|(\))([\w(])")


def _normalise(expr: str) -> str:
    """Model-style maths → Python: 3x → 3*x, 2(x+1) → 2*(x+1), (a)(b) → (a)*(b), ^ → **."""
    expr = expr.strip().replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-")
    return _IMPLICIT.sub(lambda m: f"{m[1]}*{m[2]}" if m[1] else f"{m[3]}*{m[4]}", expr)


_UNIT_RE = re.compile(r"^\s*(?P<qty>.+?)\s+(?:to|in|as|->)\s+(?P<unit>[^\d].*?)\s*$", re.IGNORECASE)


class CalcArgs(BaseModel):
    expression: str = Field(description=(
        "What to compute. Arithmetic: '2**10 / 3', 'sqrt(2) * pi'. "
        "For solve: an equation like 'x**2 - 4 = 0'. For convert: '5 miles to km', '100 degF to degC'."
    ))
    operation: Literal["evaluate", "solve", "simplify", "differentiate", "integrate", "convert"] = Field(
        "evaluate", description="evaluate (default), solve for a variable, simplify, differentiate/integrate w.r.t. x, convert units")
    variable: str = Field("x", description="Variable for solve/differentiate/integrate")


class _Worker:
    """One long-lived process doing the sympy work, killed and replaced on timeout.

    Threads can't be cancelled, so a pathological integral would otherwise burn a core
    forever. Kept warm so sympy's ~1 s import is paid once."""

    def __init__(self) -> None:
        import multiprocessing as mp
        self._ctx = mp.get_context("spawn")
        self._proc = None
        self._conn = None
        self._lock = None

    def _start(self) -> None:
        parent, child = self._ctx.Pipe()
        self._proc = self._ctx.Process(target=_serve, args=(child,), daemon=True)
        self._proc.start()
        self._conn = parent

    def _call_blocking(self, payload: dict, timeout: float) -> dict:
        if self._proc is None or not self._proc.is_alive():
            self._start()
        self._conn.send(payload)
        if not self._conn.poll(timeout):
            self._proc.kill()
            self._proc.join(1)
            self._proc = None
            return {"_fail": f"Calculation took longer than {timeout:.0f}s and was stopped. Try a simpler form."}
        return self._conn.recv()

    async def call(self, payload: dict, timeout: float) -> dict:
        import asyncio
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:                       # one calculation at a time per worker
            return await asyncio.to_thread(self._call_blocking, payload, timeout)


def _serve(conn) -> None:
    import sympy  # noqa: F401 — warm import
    while True:
        try:
            payload = conn.recv()
        except EOFError:
            return
        try:
            res = _calculate(CalcArgs.model_validate(payload))
            conn.send(res.model_dump())
        except ToolError as e:
            conn.send({"_fail": str(e)})
        except Exception as e:  # noqa: BLE001
            conn.send({"_fail": f"Couldn't compute that ({type(e).__name__})."})


_worker = _Worker()
CALC_TIMEOUT_S = 8.0


@tool("calculator",
      "Exact calculator: arithmetic, algebra (solve, simplify, differentiate, integrate) and unit "
      "conversion. Use it for any maths where a precise answer matters instead of computing in your head.",
      CalcArgs, timeout_s=15)
async def calculator(args: CalcArgs) -> ToolResult:
    out = await _worker.call(args.model_dump(), CALC_TIMEOUT_S)
    if "_fail" in out:
        raise ToolError(out["_fail"])
    return ToolResult.model_validate(out)


def _calculate(args: CalcArgs) -> ToolResult:
    import sympy
    op = args.operation
    expr = args.expression.strip() if op == "convert" else _normalise(args.expression)
    if op == "evaluate" and expr.count("=") == 1 and "==" not in expr:
        op = "solve"                      # small models often send equations to evaluate

    if op == "convert":
        m = _UNIT_RE.match(expr)
        if not m:
            raise ToolError("For convert, use the form '<amount> <unit> to <unit>', e.g. '5 miles to km'.")
        import pint
        ureg = pint.UnitRegistry(autoconvert_offset_to_baseunit=True)
        try:
            q = ureg.Quantity(m["qty"])
            out = q.to(m["unit"])
        except (pint.errors.PintError, ValueError, AttributeError) as e:
            raise ToolError(f"Couldn't convert: {e}")
        mag = f"{out.magnitude:.6g}"
        return ToolResult(ok=True, tool="calculator", content=f"{m['qty']} = {mag} {out.units:~P}",
                          data={"value": out.magnitude, "unit": str(out.units)})

    if args.variable not in _SYMBOLS:
        raise ToolError(f"Variable must be a single letter (or theta/alpha/beta), got '{args.variable}'.")
    var = sympy.Symbol(args.variable)

    if op == "solve":
        if expr.count("=") == 1 and "==" not in expr:
            lhs, rhs = expr.split("=")
            target = _sympy(lhs) - _sympy(rhs)
        else:
            target = _sympy(expr)
        sols = sympy.solve(target, var)
        text = ", ".join(f"{var} = {_fmt(s)}" for s in sols) if sols else "No solution found."
        return ToolResult(ok=True, tool="calculator", content=f"Solving {expr}: {text}",
                          data={"solutions": [str(s) for s in sols]})

    value = _sympy(expr)
    if op == "simplify":
        result = sympy.simplify(value)
    elif op == "differentiate":
        result = sympy.diff(value, var)
    elif op == "integrate":
        result = sympy.integrate(value, var)
    else:
        result = value
    label = {"evaluate": "", "simplify": "simplified: ", "differentiate": f"d/d{var}: ",
             "integrate": f"∫ d{var}: "}[op]
    text = _fmt(result) + (" + C" if op == "integrate" else "")
    return ToolResult(ok=True, tool="calculator", content=f"{expr} → {label}{text}", data={"result": str(result)})
