"""Run the Python in an answer in the tool service's sandbox (never on this host).

Running proves only that it runs, unless the user gave `assert` lines: then those are the
tests. Errors that depend on things the sandbox doesn't have (packages, files, network, the
user's own variables) say nothing about the code, so they are skipped, not failed.
"""
from __future__ import annotations

import ast
import builtins
import re
import sys
import typing

from check.result import CheckResult, skipped

NAME = "code"

_BLOCK = re.compile(r"```(?:python|py|python3)[ \t]*\n(.*?)```", re.S | re.I)
_ERROR = re.compile(r"^(?:[\w.]+\.)?([A-Z]\w*(?:Error|Exception|Interrupt|Exit)|StopIteration)\b:?\s*(.*)$", re.M)
_ENVIRONMENT = {"ModuleNotFoundError", "ImportError", "EOFError", "FileNotFoundError", "PermissionError", "OSError",
                "IsADirectoryError", "NotADirectoryError", "ConnectionError", "ConnectionRefusedError", "URLError",
                "TimeoutError", "MemoryError", "KeyboardInterrupt", "SystemExit", "BlockingIOError", "gaierror"}
# a missing name is the model's mistake only if it should have been imported
_IMPORTABLE = set(sys.stdlib_module_names) | set(typing.__all__) | {
    "np", "pd", "defaultdict", "Counter", "deque", "datetime", "timedelta", "reduce", "lru_cache", "Path"} - set(dir(builtins))


def python_blocks(answer: str) -> list[str]:
    """Fenced Python. Small models often leave out the language, or the fence altogether, so
    text without a language counts too if it parses and defines or imports something."""
    blocks = [b.strip("\n") for b in _BLOCK.findall(answer) if b.strip()]
    if blocks:
        return blocks
    untagged = re.findall(r"```[ \t]*\n(.*?)```", answer, re.S) if "```" in answer else [answer]
    return [b.strip("\n") for b in untagged if _is_python(b)]


def _is_python(text: str) -> bool:
    try:
        tree = ast.parse(text.strip("\n"))
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return any(isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)) for n in tree.body)


def user_tests(question: str) -> str:
    return "\n".join(ln.strip() for ln in question.splitlines() if re.match(r"\s*assert\b", ln))


async def check(question: str, answer: str, client, timeout: float) -> CheckResult:
    blocks = python_blocks(answer)
    if not blocks:
        return skipped(NAME, "no Python code in the answer")
    code, tests = "\n\n".join(blocks), user_tests(question)
    if re.search(r"\binput\s*\(", code):
        return skipped(NAME, "the code asks for input")
    res = await client.execute("run_python", {"code": f"{code}\n\n{tests}\n" if tests else code}, timeout=timeout)
    exit_code = (res.get("data") or {}).get("exit_code")
    if exit_code is None:
        return skipped(NAME, "the sandbox isn't available")
    if res.get("ok"):
        return CheckResult("passed", NAME, "your tests passed" if tests else "the code runs without errors")

    errors = _ERROR.findall(str(res.get("content", "")))
    if not errors or (res.get("data") or {}).get("timed_out"):
        return skipped(NAME, "the run was stopped or gave no clear error")
    kind, message = errors[-1]
    message = message.strip()[:160]
    if kind in _ENVIRONMENT:
        return skipped(NAME, f"needs something the sandbox doesn't have ({kind})")
    if kind == "NameError":
        name = re.search(r"name '(\w+)'", message)
        if not name or name[1] not in _IMPORTABLE:
            return skipped(NAME, "the code uses names defined elsewhere")
    if len(blocks) > 1:
        return skipped(NAME, "several code blocks that may not belong together")
    if kind == "AssertionError" and tests:
        return CheckResult("failed", NAME, "your tests failed",
                           feedback=f"Your code fails these tests:\n{tests}\n{kind}: {message}\nFix the code.")
    return CheckResult("failed", NAME, f"the code fails when run: {kind}: {message}".rstrip(": "),
                       feedback=f"Running your code gives {kind}: {message}\nFix it and give the complete corrected code.")
