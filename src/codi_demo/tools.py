"""Tools given to the Deep Agent. Writes to the phone are gated by `interrupt_on` in agent.py.

There is deliberately no tool that sends a message.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from .data import KST, Dataset
from .phone import PhoneDriver, require_fake_number
from .redact import ScreenRedactor
from .trace import RunTrace

READ_TOOLS = ("check_absences", "read_phone_screen")
APPROVAL_TOOLS = ("add_calendar_event", "prepare_message")


def parse_local_datetime(value: str) -> datetime:
    """Parse 'YYYY-MM-DDTHH:MM' (academy local time, KST) or an ISO string with an offset."""
    dt = datetime.fromisoformat(value.strip().replace(" ", "T"))
    return dt if dt.tzinfo else dt.replace(tzinfo=KST)


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


@dataclass
class DemoContext:
    dataset: Dataset
    phone: PhoneDriver
    trace: RunTrace
    redactor: ScreenRedactor = field(default_factory=ScreenRedactor)


def build_tools(ctx: DemoContext) -> list[BaseTool]:
    def run(name: str, args: dict[str, Any], fn) -> str:
        try:
            result = fn()
            ctx.trace.record_tool_call(name, args, result, ok=not (isinstance(result, dict) and result.get("error")))
        except Exception as exc:  # report every failure to the model and the log instead of crashing
            result = {"error": f"{type(exc).__name__}: {exc}"}
            ctx.trace.record_tool_call(name, args, result, ok=False)
        return _dump(result)

    def check_absences(date: str) -> str:
        """Read the attendance book for a date (YYYY-MM-DD) and list absent students with the
        absence reason, whether it was excused, whether the lesson was already made up, what lesson
        was missed, whether that lesson matters, the parent label and the class's make-up slots."""
        return run("check_absences", {"date": date}, lambda: ctx.dataset.absences(date))

    def read_phone_screen() -> str:
        """Read the visible text of the phone's current screen. Use it to verify an action.
        For privacy only text that our own actions put on screen (plus common UI labels) is
        returned; other text is dropped and phone-number-like digits are masked.
        If the result is empty the app may still be loading: read again (up to 3 times)."""
        def _read():
            ctx.phone.ensure_safe_device()
            raw = ctx.phone.read_screen()
            texts, dropped = ctx.redactor.redact(raw)
            out: dict[str, Any] = {"visible_text": texts, "empty": not raw,
                                   "redacted_items": dropped}
            if not raw:
                out["hint"] = "화면 텍스트가 비어 있습니다. 앱이 아직 열리는 중일 수 있으니 다시 읽어 보세요."
            return out
        return run("read_phone_screen", {}, _read)

    def add_calendar_event(title: str, start: str, end: str, note: str) -> str:
        """Add a make-up class to the phone's Calendar app. start/end are academy local time
        'YYYY-MM-DDTHH:MM'. Requires the owner's approval (the run pauses for it)."""
        args = {"title": title, "start": start, "end": end, "note": note}

        def _add():
            begin, finish = parse_local_datetime(start), parse_local_datetime(end)
            if finish <= begin:
                return {"error": "end must be after start"}
            ctx.phone.ensure_safe_device()
            ctx.redactor.add_own(title, note)
            return ctx.phone.add_calendar_event(title, begin, finish, note)
        return run("add_calendar_event", args, _add)

    def prepare_message(to_label: str, body: str) -> str:
        """Open the SMS composer prefilled for a parent (use the parent_label from check_absences,
        e.g. '학생A 학부모') and STOP before sending. The owner sends it personally.
        Requires the owner's approval (the run pauses for it)."""
        args = {"to_label": to_label, "body": body}

        def _prepare():
            try:
                number = ctx.dataset.parent_phone(to_label)
            except KeyError:
                return {"error": f"unknown parent label '{to_label}'; use parent_label from check_absences"}
            number = require_fake_number(number)  # refuses anything but 010-0000-XXXX
            ctx.phone.ensure_safe_device()
            ctx.redactor.add_own(body, to_label)
            result = ctx.phone.prepare_sms(number, body)
            return {**result, "to_label": to_label, "to_number_fake": number,
                    "note": "작성 화면만 열었고 보내기는 누르지 않았습니다. 발송은 원장님이 직접 합니다."}
        return run("prepare_message", args, _prepare)

    def record_decision(student: str, makeup_needed: bool, reason: str) -> str:
        """Record your make-up class judgment for one absent student (needed or not, and why).
        Call it once per absent student before any phone action. It only writes to the run log."""
        ctx.trace.record_decision(student, makeup_needed, reason)
        return _dump({"recorded": True})

    fns = [check_absences, read_phone_screen, add_calendar_event, prepare_message, record_decision]
    return [StructuredTool.from_function(fn) for fn in fns]
