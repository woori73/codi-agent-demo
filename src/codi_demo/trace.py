"""Run log: one JSON file per run with everything a reviewer needs to audit it."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage

from .data import KST


def _now() -> datetime:
    return datetime.now(KST)


def message_text(content: Any) -> str:
    """Plain text of a message content (str or list of content blocks)."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content or []:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(p for p in parts if p)


def serialize_message(msg: BaseMessage) -> dict[str, Any]:
    if isinstance(msg, AIMessage):
        out: dict[str, Any] = {"role": "assistant", "text": message_text(msg.content)}
        thinking = [b.get("thinking", "") for b in msg.content if isinstance(b, dict)
                    and b.get("type") == "thinking"] if isinstance(msg.content, list) else []
        if any(thinking):
            out["thinking_summary"] = "\n".join(t for t in thinking if t)
        if msg.tool_calls:
            out["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in msg.tool_calls]
        return out
    if isinstance(msg, ToolMessage):
        return {"role": "tool", "name": msg.name, "status": msg.status, "text": message_text(msg.content)}
    if isinstance(msg, HumanMessage):
        return {"role": "user", "text": message_text(msg.content)}
    return {"role": msg.type, "text": message_text(msg.content)}


class RunTrace:
    def __init__(self, case: str, inputs: dict[str, Any], clock: Callable[[], datetime] = _now) -> None:
        self.clock = clock
        self.case = re.sub(r"[^A-Za-z0-9_.-]+", "-", case).strip("-") or "run"
        self.started_at = clock()
        self.inputs = inputs
        self.meta: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []
        self.final_report = ""
        self.error: str | None = None

    def _event(self, kind: str, **data: Any) -> dict[str, Any]:
        ev = {"seq": len(self.events) + 1, "at": self.clock().isoformat(timespec="seconds"), "type": kind, **data}
        self.events.append(ev)
        return ev

    def record_tool_call(self, name: str, args: dict[str, Any], result: Any, ok: bool = True) -> None:
        self._event("tool_call", tool=name, args=args, result=result, ok=ok)

    def record_approval(self, tool: str, args: dict[str, Any], approved: bool, reason: str = "") -> None:
        self._event("approval", tool=tool, args=args, decision="approved" if approved else "rejected",
                    reason=reason)

    def record_decision(self, student: str, makeup_needed: bool, reason: str) -> None:
        self._event("decision", student=student, makeup_needed=makeup_needed, reason=reason)

    def note(self, text: str, **data: Any) -> None:
        self._event("note", text=text, **data)

    def set_messages(self, messages: list[BaseMessage]) -> None:
        self.messages = [serialize_message(m) for m in messages]

    def summary(self) -> dict[str, Any]:
        done, held = [], []
        for ev in self.events:
            if ev["type"] == "tool_call" and ev["tool"] in ("add_calendar_event", "prepare_message"):
                (done if ev["ok"] else held).append(
                    {"tool": ev["tool"], "args": ev["args"],
                     "status": "executed" if ev["ok"] else f"failed: {ev['result']}"})
            if ev["type"] == "approval" and ev["decision"] == "rejected":
                held.append({"tool": ev["tool"], "args": ev["args"], "status": "보류 (원장 거절)",
                             "보류 사유": ev["reason"]})
        return {
            "decisions": [{k: ev[k] for k in ("student", "makeup_needed", "reason")}
                          for ev in self.events if ev["type"] == "decision"],
            "actions_done": done,
            "actions_held": held,
            "message_sent": False,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "case": self.case,
            "started_at": self.started_at.isoformat(timespec="seconds"),
            "finished_at": self.clock().isoformat(timespec="seconds"),
            "input": self.inputs,
            "meta": self.meta,
            "summary": self.summary(),
            "final_report": self.final_report,
            "error": self.error,
            "events": self.events,
            "messages": self.messages,
        }

    def write(self, runs_dir: str | Path) -> Path:
        runs_dir = Path(runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        path = runs_dir / f"{self.started_at:%Y%m%d-%H%M%S}_{self.case}.json"
        path.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2, default=str), encoding="utf-8")
        return path
