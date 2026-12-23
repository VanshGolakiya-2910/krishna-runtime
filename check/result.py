from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CheckResult:
    """status: passed | failed | skipped. `skipped` means "can't judge", never "wrong"."""
    status: str
    checker: str
    detail: str = ""        # shown to the user in the footer (passed / failed)
    feedback: str = ""      # sent back to the model on a retry (failed)
    cost_ms: float = 0.0

    def to_dict(self) -> dict:
        return {"status": self.status, "checker": self.checker, "detail": self.detail,
                "cost_ms": round(self.cost_ms, 1)}


def skipped(checker: str, why: str) -> CheckResult:
    return CheckResult("skipped", checker, why)
