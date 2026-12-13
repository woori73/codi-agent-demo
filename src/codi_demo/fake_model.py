"""Scripted fake chat model for trying the demo (and running tests) without an API key.

It is NOT an LLM. It follows a fixed rule (make-up needed if the missed lesson matters and it
was not already made up) and replays the conversation each turn to decide the next tool call.
Submitted run logs come from the real Claude model; this exists only for keyless trials.
"""

from __future__ import annotations

import json
import re
from collections.abc import Generator
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

MAX_SCREEN_READS = 3

Step = tuple[str, str | None, dict[str, Any] | None]  # (text, tool name, tool args)


def judge(student: dict[str, Any]) -> tuple[bool, str]:
    """The fake model's fixed judgment rule."""
    if student["already_made_up"]:
        return False, f"이미 보충 완료 ({student.get('note') or '보강 기록 있음'}) - 추가 보강 불필요"
    if not student["lesson_matters"]:
        return False, f"놓친 수업이 '{student['missed_lesson']}'로 진도·시험 영향이 없어 보강 불필요"
    excused = "사전 연락된 결석" if student["excused"] else "무단 결석"
    return True, f"{excused}이지만 '{student['missed_lesson']}'을(를) 놓쳐 시험 대비에 영향 - 보강 필요"


def _rejected(msg: ToolMessage) -> str | None:
    if msg.status == "error" and "rejected" in str(msg.content):
        m = re.search(r"보류 사유:\s*(.*)", str(msg.content), re.S) or \
            re.search(r"reason:\s*(.*)", str(msg.content), re.S)
        return (m.group(1).strip() if m else "사유 없음")
    return None


def _failed(msg: ToolMessage) -> str | None:
    try:
        data = json.loads(msg.content)
    except (TypeError, ValueError):
        return None
    if isinstance(data, dict):
        if data.get("error"):
            return data["error"]
        if data.get("saved") is False:
            return data.get("detail", "저장되지 않음")
    return None


def _plan(date: str) -> Generator[Step, ToolMessage, None]:
    res = yield (f"{date} 출결부터 확인하겠습니다.", "check_absences", {"date": date})
    data = json.loads(res.content)
    absent = data.get("absent", [])
    needed = []
    for s in absent:
        ok, reason = judge(s)
        if ok:
            needed.append(s)
        yield (f"{s['student']} 판단: {reason}", "record_decision",
               {"student": s["student"], "makeup_needed": ok, "reason": reason})

    done, held, skipped = [], [], [s for s in absent if s not in needed]

    def verify(what: str) -> Generator[Step, ToolMessage, str]:
        for attempt in range(1, MAX_SCREEN_READS + 1):
            text = f"{what} 결과를 화면에서 확인합니다." if attempt == 1 else \
                f"화면이 비어 있어 다시 읽습니다 ({attempt}/{MAX_SCREEN_READS})."
            r = yield (text, "read_phone_screen", {})
            screen = json.loads(r.content)
            if not screen.get("empty") and not screen.get("error"):
                return " / ".join(screen["visible_text"][:4])
        return "화면 확인 실패"

    for s in needed:
        slot = s["makeup_slots"][0]
        title = f"보강: {s['student']} ({s['class']})"
        note = f"{date} 결석 ({s['absence_reason']}) - 놓친 수업: {s['missed_lesson']}"
        r = yield (f"{s['student']} 보강 일정을 {slot['start']}에 잡겠습니다. 원장님 승인을 요청합니다.",
                   "add_calendar_event", {"title": title, "start": slot["start"], "end": slot["end"],
                                          "note": note})
        if (reason := _rejected(r)) is not None:
            held.append(f"{s['student']}: 보강 일정 보류 - 보류 사유: {reason} (안내 문자도 준비하지 않음)")
            continue
        if (err := _failed(r)) is not None:
            held.append(f"{s['student']}: 캘린더 저장 실패로 중단 - {err}")
            continue
        cal_screen = yield from verify("캘린더 저장")
        body = (f"[데모 학원] 안녕하세요, {s['parent_label']}님. {date} 결석으로 놓친 "
                f"'{s['missed_lesson']}' 보강을 {slot['start'].replace('T', ' ')}~{slot['end'][11:]}에 "
                f"진행하려 합니다. 가능 여부 회신 부탁드립니다.")
        r = yield (f"{s['parent_label']}께 보낼 안내 문자를 준비합니다 (보내기 직전까지만).",
                   "prepare_message", {"to_label": s["parent_label"], "body": body})
        if (reason := _rejected(r)) is not None:
            done.append(f"{s['student']}: 캘린더 보강 일정 추가 (화면: {cal_screen})")
            held.append(f"{s['student']}: 안내 문자 보류 - 보류 사유: {reason}")
            continue
        if (err := _failed(r)) is not None:
            done.append(f"{s['student']}: 캘린더 보강 일정 추가 (화면: {cal_screen})")
            held.append(f"{s['student']}: 문자 작성 실패 - {err}")
            continue
        sms_screen = yield from verify("문자 작성 화면")
        done.append(f"{s['student']}: 캘린더 보강 일정 추가 (화면: {cal_screen}); "
                    f"학부모 안내 문자 작성 화면까지 준비 - 보내기는 누르지 않음 (화면: {sms_screen})")

    lines = [f"## {date} 결석 보강 처리 보고 (스크립트 가짜 모델 실행)", "", "### 한 일"]
    lines += [f"- {d}" for d in done] or ["- 없음"]
    lines += ["", "### 보류한 일"] + ([f"- {h}" for h in held] or ["- 없음"])
    lines += ["", "### 보강 불필요 판단"]
    lines += [f"- {s['student']}: {judge(s)[1]}" for s in skipped] or ["- 없음"]
    lines += ["", "문자는 하나도 발송하지 않았습니다. 준비된 문자는 원장님이 확인 후 직접 보내 주세요."]
    yield ("\n".join(lines), None, None)


def next_step(messages: list[BaseMessage]) -> AIMessage:
    human = next((m for m in messages if isinstance(m, HumanMessage)), None)
    text = human.content if human and isinstance(human.content, str) else ""
    m = re.search(r"\d{4}-\d{2}-\d{2}", text)
    date = m.group(0) if m else "2026-12-18"
    results = [m for m in messages if isinstance(m, ToolMessage)]
    gen = _plan(date)
    step = next(gen)
    for r in results:
        step = gen.send(r)
    say, tool, args = step
    if tool is None:
        return AIMessage(content=say)
    call_id = f"fake_call_{len(results) + 1:02d}_{tool}"
    return AIMessage(content=say, tool_calls=[{"name": tool, "args": args, "id": call_id, "type": "tool_call"}])


class ScriptedDemoChatModel(BaseChatModel):
    """Deterministic stand-in for Claude. See module docstring."""

    @property
    def _llm_type(self) -> str:
        return "scripted-demo-fake"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "ScriptedDemoChatModel":
        return self

    def _generate(self, messages: list[BaseMessage], stop: Any = None, run_manager: Any = None,
                  **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=next_step(messages))])
