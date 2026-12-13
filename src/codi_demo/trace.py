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


PHONE_WRITES = ("add_calendar_event", "remove_calendar_event", "prepare_message")
EXTERNAL_ACTIONS = PHONE_WRITES + ("ask_assistants",)


class RunTrace:
    """One run log per replayed scenario. Every entry carries the trigger (input event) it belongs to."""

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
        self.trigger = 0
        self.listeners: list[Callable[[dict[str, Any]], None]] = []  # e.g. the live panel (--panel)

    def _event(self, kind: str, **data: Any) -> dict[str, Any]:
        ev = {"seq": len(self.events) + 1, "at": self.clock().isoformat(timespec="seconds"), "type": kind,
              **({"trigger": self.trigger} if self.trigger else {}), **data}
        self.events.append(ev)
        for listen in self.listeners:
            try:
                listen(ev)
            except Exception:  # a display must never break the run
                pass
        return ev

    def begin_trigger(self, event: dict[str, Any]) -> int:
        self.trigger += 1
        self._event("trigger", input_event=event)
        return self.trigger

    def end_trigger(self, report: str) -> None:
        mine = [e for e in self.events if e.get("trigger") == self.trigger]
        acted = any(e["type"] in ("approval",) or (e["type"] == "tool_call" and e["tool"] in EXTERNAL_ACTIONS)
                    or (e["type"] == "tool_call" and e["tool"] == "write_review_plan") for e in mine)
        self._event("trigger_result", outcome="acted" if acted else "silent", report=report)

    def record_tool_call(self, name: str, args: dict[str, Any], result: Any, ok: bool = True) -> None:
        self._event("tool_call", tool=name, args=args, result=result, ok=ok)

    def record_approval(self, tool: str, args: dict[str, Any], approved: bool, reason: str = "") -> None:
        self._event("approval", tool=tool, args=args, decision="approved" if approved else "rejected",
                    reason=reason)

    def record_decision(self, student: str, action: str, reason: str, evidence: list[str] | None = None,
                        proposal_id: str = "") -> None:
        self._event("decision", student=student, action=action, reason=reason, evidence=evidence or [],
                    proposal_id=proposal_id)

    def record_plan(self, todos: Any) -> None:
        self._event("plan", todos=todos)

    def record_subagent(self, subagent: str, brief: str, result: str) -> None:
        self._event("subagent", subagent=subagent, brief=brief, result=result)

    def record_panel(self, kind: str, **data: Any) -> None:
        """Asking assistants: arrival order, timings (1st vs later runs), the teacher's decision."""
        self._event(kind, **data)

    def note(self, text: str, **data: Any) -> None:
        self._event("note", text=text, **data)

    def add_messages(self, messages: list[BaseMessage]) -> None:
        self.messages.append({"trigger": self.trigger, "messages": [serialize_message(m) for m in messages]})

    def set_messages(self, messages: list[BaseMessage]) -> None:
        self.messages = [{"trigger": self.trigger, "messages": [serialize_message(m) for m in messages]}]

    def summary(self) -> dict[str, Any]:
        per: list[dict[str, Any]] = []
        for ev in self.events:
            if ev["type"] == "trigger":
                per.append({"trigger": ev["trigger"], "event": ev["input_event"], "decisions": [],
                            "actions_done": [], "actions_held": [], "outcome": None})
                continue
            if not per:
                per.append({"trigger": 0, "event": None, "decisions": [], "actions_done": [],
                            "actions_held": [], "outcome": None})
            cur = per[-1]
            if ev["type"] == "decision":
                cur["decisions"].append({k: ev[k] for k in ("student", "action", "reason", "proposal_id")})
            elif ev["type"] == "tool_call" and ev["tool"] in EXTERNAL_ACTIONS:
                ok = ev["ok"] and ev["result"].get("saved", True) is not False \
                    and ev["result"].get("removed", True) is not False
                (cur["actions_done"] if ok else cur["actions_held"]).append(
                    {"tool": ev["tool"], "args": ev["args"],
                     "status": "executed" if ok else f"not done: {ev['result']}"})
            elif ev["type"] == "approval" and ev["decision"] == "rejected":
                cur["actions_held"].append({"tool": ev["tool"], "args": ev["args"], "status": "보류 (거절)",
                                            "보류 사유": ev["reason"]})
            elif ev["type"] == "trigger_result":
                cur["outcome"] = ev["outcome"]
        return {"triggers": per, "message_sent": False}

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
