"""Human approval policies used when the agent pauses before a phone write."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class ApprovalDecision:
    approved: bool
    reason: str = ""

    def to_hitl(self) -> dict[str, Any]:
        """The decision format expected by LangChain's HumanInTheLoopMiddleware."""
        if self.approved:
            return {"type": "approve"}
        return {"type": "reject", "message": f"원장 보류. 보류 사유: {self.reason or '사유 미기재'}"}


_YES = ("y", "yes", "예", "네", "ㅇ")
_NO = ("n", "no", "아니오", "아니요", "ㄴ")


def normalize_answer(raw: str) -> str:
    """Drop invisible characters (BOM, zero-width, control) that piped or pasted input can carry."""
    kept = [ch for ch in raw if unicodedata.category(ch) not in ("Cf", "Cc", "Zs")]
    return "".join(kept).lower()


class Approver(Protocol):
    def decide(self, tool: str, args: dict[str, Any], description: str = "") -> ApprovalDecision: ...


class AutoApprover:
    def decide(self, tool, args, description=""):
        return ApprovalDecision(True, "auto-approve (녹화용)")


class AutoRejecter:
    def __init__(self, reason: str) -> None:
        self.reason = reason

    def decide(self, tool, args, description=""):
        return ApprovalDecision(False, self.reason)


class InteractiveApprover:
    def __init__(self, input_fn: Callable[[str], str] = input, print_fn: Callable[..., None] = print) -> None:
        self.input_fn = input_fn
        self.print_fn = print_fn

    def decide(self, tool, args, description=""):
        self.print_fn("\n" + "=" * 60)
        self.print_fn(f"[승인 요청] 휴대폰 작업: {tool}")
        self.print_fn(json.dumps(args, ensure_ascii=False, indent=2))
        if description:
            self.print_fn(description)
        while True:
            answer = normalize_answer(self.input_fn("승인할까요? (y/n): "))
            if answer in _YES:
                return ApprovalDecision(True, "")
            if answer in _NO:
                break
            self.print_fn("y 또는 n으로 답해 주세요.")
        reason = ""
        while not reason:
            reason = self.input_fn("보류 사유를 입력하세요: ").strip()
        return ApprovalDecision(False, reason)
