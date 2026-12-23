"""Verify the arithmetic written in an answer: every "a op b = c" step made of plain numbers.

Questions that can be solved outright never reach a model (MathSolverStage answers them), so
re-solving the question would check almost nothing. Checking the steps works on word problems.
It proves the arithmetic, not the reasoning — the footer says exactly that.

False alarms cost more than misses, so anything ambiguous is ignored: steps that touch a
variable or a unit, modular / non-decimal arithmetic, and lines that discuss a wrong value.
"""
from __future__ import annotations

import ast
import re
from fractions import Fraction

from check.result import CheckResult, skipped

NAME = "arithmetic"

_LATEX = (
    (re.compile(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}"), r"((\1)/(\2))"),
    (re.compile(r"\\text\s*\{[^{}]*\}"), " "),
    (re.compile(r"\\(?:times|cdot)"), "*"),
    (re.compile(r"\\div"), "/"),
    (re.compile(r"\\(?:left|right|,|;|!|\(|\)|\[|\])"), " "),
    (re.compile(r"\\([%$])"), r"\1"),
)
_NUM = r"\d+(?:\.\d+)?"
_LHS = rf"[(\s]*{_NUM}[\d\s+\-*/^().%]*"
_STEP = re.compile(rf"(?P<lhs>{_LHS})=\s*(?P<rhs>-?\s*{_NUM})(?P<pct>\s*%)?")
_AMBIGUOUS = re.compile(r"\b(mod|modulo|binary|hex|hexadecimal|octal|base[- ]?\d+)\b", re.I)
_DISCUSSES_ERROR = re.compile(
    r"\b(wrong|incorrect|mistake|error|not|isn't|doesn't|suppose|assume|if|instead|false|try|guess)\b|≠|!=|\?", re.I)
_SCALE_WORD = re.compile(r"\s*(?:thousand|lakh|million|crore|billion|trillion|remainder|r\b|[kKmM]\b)", re.I)


def _evaluate(expr: str) -> Fraction:
    """Exact value of a numeric expression. Raises ValueError for anything else."""
    def ev(n: ast.AST) -> Fraction:
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return Fraction(ast.get_source_segment(expr, n) or str(n.value))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div) and b:
                return a / b
            if isinstance(n.op, ast.Pow) and b.denominator == 1 and abs(b) <= 64 and abs(a) <= 10**6 and (a or b > 0):
                return a ** int(b)
        raise ValueError("not plain arithmetic")
    try:
        return ev(ast.parse(expr, mode="eval").body)
    except (SyntaxError, RecursionError, MemoryError) as e:
        raise ValueError(str(e)) from e


def _clean(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    for pat, rep in _LATEX * 2:                       # twice: fractions inside fractions
        text = pat.sub(rep, text)
    text = re.sub(r"(?m)^\s*(?:[-*•]|\d+[.)])\s+", "", text)                             # list markers
    text = re.sub(r"\*\*(?!\s*\d)|(?<!\d)(?<!\d\s)\*\*|__|`|\*(?=[A-Za-z])|[₹$€£]|\b(?:Rs\.?|INR)\s*", "", text)     # markdown, currency
    text = re.sub(r"(?<=\d)\s*[xX]\s*(?=[\d(])", " * ", text)                          # 3 x 4
    text = re.sub(r"(?<=\d),(?=\d{2,3}(?:\D|$))", "", text)                              # 1,385 and 1,00,000
    return text.replace("×", "*").replace("·", "*").replace("÷", "/").replace("−", "-").replace("–", "-")


def _matches(exact: Fraction, shown: str) -> bool:
    """Equal, or equal once rounded (or cut) to the digits shown."""
    value = Fraction(shown)
    if value == exact:
        return True
    if exact.denominator == 1 and "." not in shown:
        return False                                   # whole numbers must match exactly
    unit = Fraction(1, 10 ** (len(shown.split(".")[1]) if "." in shown else 0))
    return abs(value - exact) < unit


def _fmt(v: Fraction) -> str:
    return str(v.numerator) if v.denominator == 1 else f"{float(v):.6g}"


def steps(answer: str) -> list[tuple[str, str, Fraction, bool]]:
    """(left side, stated value, exact value, ok) for every step that can be judged."""
    text = _clean(answer)
    if _AMBIGUOUS.search(text):
        return []
    out = []
    for line in text.splitlines():
        if _DISCUSSES_ERROR.search(line):
            continue
        pos = 0
        while m := _STEP.search(line, pos):
            pos = m.start("rhs")                       # the value may start the next step: a+b = c+d = e
            lhs, rhs = m["lhs"].strip(), m["rhs"].replace(" ", "")
            before, after = line[:m.start("lhs")].rstrip(), line[m.end():]
            if not re.search(r"\d\s*%?\s*\)*\s*[+\-*/^]", lhs):
                continue                               # "12 = 12", no operation
            if before and (before[-1] in "+-*/^(<>≈~" or before[-1].isalnum() and not line[m.start("lhs")].isspace()):
                continue                               # the left side starts mid-expression
            if re.match(r"\s*[+\-*/^(]|[A-Za-z_\d]|\.\d|\s*[a-z]\s*(?:[+\-*/=)]|$)", after) or _SCALE_WORD.match(after) \
                    or re.match(r"\s*,\s*\d{3}(?!\d)", after):
                continue                               # the value is only part of the right side ("53, 000")
            if lhs.count("(") != lhs.count(")"):
                continue
            if not m["pct"] and re.search(rf"[+-]\s*{_NUM}\s*%", lhs):
                continue                               # "100 - 20% = 80" means 20% of the 100
            expr = re.sub(rf"({_NUM})\s*%", r"(\1/100)", lhs).replace("^", "**")
            try:
                exact = _evaluate(expr)
            except (ValueError, ZeroDivisionError, OverflowError):
                continue
            shown = exact * 100 if m["pct"] else exact
            ok = _matches(shown, rhs) or bool(m["pct"]) and _matches(exact, rhs)
            if not ok and _matches(exact * 100, rhs):
                ok = True                              # "15 / 60 = 25" said as a percentage
            out.append((lhs, rhs + ("%" if m["pct"] else ""), shown, ok))
    return out


def check(answer: str) -> CheckResult:
    found = steps(answer)
    if not found:
        return skipped(NAME, "no plain arithmetic steps in the answer")
    bad = [s for s in found if not s[3]]
    if bad:
        lhs, shown, exact, _ = bad[0]
        lhs = re.sub(r"\s+", " ", lhs)
        return CheckResult(
            "failed", NAME, f"{lhs} = {shown} looks wrong: it's {_fmt(exact)}",
            feedback=f"This step is wrong: {lhs} = {shown}. The correct value is {_fmt(exact)}. "
                     "Solve the problem again from the start with correct arithmetic.")
    n = len(found)
    return CheckResult("passed", NAME, f"arithmetic checked ({n} step{'s' if n > 1 else ''})")


# ── final answers (voting and the offline evaluation) ─────────────────────────
_BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}")
_STATED = re.compile(r"\banswer\b\s*(?:is|:|=)*\s*([^\n]*)", re.I)
_SIGNED = re.compile(rf"-?{_NUM}")


def final_number(answer: str) -> float | None:
    """The number an answer settles on: \\boxed{}, else after the last "answer", else the last line's."""
    for m in (*reversed(_BOXED.findall(answer)), *reversed(_STATED.findall(_clean(answer)))):
        m = re.sub(r"(?<=\d),\s+(?=\d{3}(?!\d))", "", m)     # "53, 000"
        if nums := _SIGNED.findall(_clean(m)):
            return float(nums[-1] if "=" in m else nums[0])
    for line in reversed(_clean(answer).splitlines()):
        if nums := _SIGNED.findall(line):
            return float(nums[-1])
    return None
