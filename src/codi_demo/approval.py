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
    edited_args: dict[str, Any] | None = None  # approved with changed arguments (e.g. another option)

    def to_hitl(self, tool: str = "") -> dict[str, Any]:
        """The decision format expected by LangChain's HumanInTheLoopMiddleware."""
        if self.approved and self.edited_args is not None and tool:
            return {"type": "edit", "edited_action": {"name": tool, "args": self.edited_args}}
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

    def _choose(self, args: dict[str, Any], description: str) -> ApprovalDecision:
        """decide_opinion: approve the recommendation, pick another option, or reject all."""
        options = dict(args.get("options") or {})
        options.setdefault("mixed", "두 안 병행")
        self.print_fn("\n" + "=" * 60)
        self.print_fn("[결정 요청] 종합의견을 보고 채택할 안을 고르세요")
        if description:
            self.print_fn(description)
        for key, text in options.items():
            mark = "  (추천)" if key == args.get("choice") else ""
            self.print_fn(f"  {key}: {text}{mark}")
        keys = {k.lower(): k for k in options}
        while True:
            answer = normalize_answer(self.input_fn(
                f"채택할 안 (y = 추천 {args.get('choice')}, {'/'.join(options)} = 직접 선택, n = 모두 거절): "))
            if answer in _YES:
                return ApprovalDecision(True, "")
            if answer in keys:
                key = keys[answer]
                return ApprovalDecision(True, "") if key == args.get("choice") else \
                    ApprovalDecision(True, "", edited_args={**args, "choice": key})
            if answer in _NO:
                break
            self.print_fn("y, 선택지 키, 또는 n으로 답해 주세요.")
        reason = ""
        while not reason:
            reason = self.input_fn("거절 사유를 입력하세요: ").strip()
        return ApprovalDecision(False, reason)

    def decide(self, tool, args, description=""):
        if tool == "decide_opinion":
            return self._choose(args, description)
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
