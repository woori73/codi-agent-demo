"""Scripted fake chat model for trying the demo (and running tests) without an API key.

It is NOT an LLM. It follows fixed rules written for the demo data (duplicate hash -> silent,
careless slip on a resolved concept -> silent, concept gap -> plan, reviewed concept wrong again ->
next untried style, regrade removes the only gap -> withdraw, exam moved before the session ->
re-slot, held proposal -> not re-proposed) and replays the conversation each turn to decide the
next tool call. It also plays the worksheet-writer subagent. Submitted logs come from Claude.
"""

from __future__ import annotations

import json
import re
from collections.abc import Generator
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult

MAX_SCREEN_READS = 3
WRITER_MARK = "[worksheet-writer brief]"
WEEKDAYS = "월화수목금토일"
CONCEPT_GAP = ("개념 오해", "미응답")
URGENT_DAYS = 5

Step = tuple[str, str | None, dict[str, Any] | None]  # (text, tool name, tool args)
Gen = Generator[Step, ToolMessage, None]


def J(msg: ToolMessage) -> Any:
    content = msg.content if isinstance(msg.content, str) else "".join(
        b if isinstance(b, str) else b.get("text", "") for b in (msg.content or []))
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        pass
    # a reviewer-edited call: the middleware puts a notice before the tool's JSON
    start = content.find("{", content.find("Tool response:") if "Tool response:" in content else 0)
    try:
        return json.loads(content[start:]) if start >= 0 else {}
    except ValueError:
        return {}


def _rejected(msg: ToolMessage) -> str | None:
    if msg.status == "error" and "rejected" in str(msg.content):
        m = re.search(r"보류 사유:\s*(.*)", str(msg.content), re.S) or \
            re.search(r"reason:\s*(.*)", str(msg.content), re.S)
        return m.group(1).strip() if m else "사유 없음"
    return None


def _failed(msg: ToolMessage) -> str | None:
    data = J(msg)
    if isinstance(data, dict):
        if data.get("error"):
            return data["error"]
        if data.get("saved") is False or data.get("removed") is False:
            return data.get("detail", "실행되지 않음")
    return None


def _d(stamp: str) -> date:
    return date.fromisoformat(stamp[:10])


def _overlaps(a: dict[str, str], b: dict[str, str]) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


def pick_slot(cal: dict[str, Any], not_before: str, exam_date: str, no_days: list[str],
              ignore_event: str = "") -> dict[str, str] | None:
    """First study-room slot at/after `not_before`, before the exam, on an allowed day, free of
    the teacher's busy blocks and of sessions already booked (except `ignore_event`)."""
    taken = cal.get("owner_busy", []) + [s for s in cal.get("codi_sessions", []) if s["event_id"] != ignore_event]
    for slot in sorted(cal.get("session_slots", []), key=lambda s: s["start"]):
        if slot["start"] < not_before or slot["start"][:10] >= exam_date:
            continue
        if WEEKDAYS[_d(slot["start"]).weekday()] in no_days:
            continue
        if any(_overlaps(slot, b) for b in taken):
            continue
        return slot
    return None


def analyse(sheet: dict[str, Any], hist: dict[str, Any], styles: list[str]) -> tuple[list[dict], list[dict]]:
    """Split wrong items into concept gaps (need a session) and slips (no session)."""
    by_concept: dict[str, list[dict]] = {}
    for it in sheet["items"]:
        if not it["correct"]:
            by_concept.setdefault(it["concept"], []).append(it)
    gaps, slips = [], []
    for concept, items in by_concept.items():
        h = hist.get("concepts", {}).get(concept)
        if not any(i.get("wrong_type") in CONCEPT_GAP for i in items):
            slips.append({"concept": concept, "items": items, "resolved": bool(h and h.get("resolved"))})
            continue
        tried = [t["style"] for t in (h or {}).get("tried_styles", [])]
        order = styles or ["예시", "단계별", "그림"]
        style = next((s for s in order if s not in tried), order[0])
        repeated = bool(tried)
        if repeated:
            last = h["tried_styles"][-1]
            why = (f"{last['date']}에 '{last['style']}' 방식으로 복습({last['result']})했지만 다시 개념 오해로 틀림 "
                   f"→ 같은 방식을 반복하지 않고 아직 써 보지 않은 '{style}' 방식으로 바꿈 (학생 선호 순서 {order})")
        else:
            why = f"처음 드러난 개념 빈틈 → 학생 선호 순서 {order}의 첫 방식 '{style}'"
        gaps.append({"concept": concept, "nos": [i["no"] for i in items], "notes": [i.get("note", "") for i in items],
                     "repeated": repeated, "tried": tried, "style": style, "why_style": why})
    return gaps, slips


def _verify(what: str) -> Generator[Step, ToolMessage, str]:
    for attempt in range(1, MAX_SCREEN_READS + 1):
        text = f"{what} 결과를 화면에서 확인합니다." if attempt == 1 else \
            f"화면이 비어 있어 다시 읽습니다 ({attempt}/{MAX_SCREEN_READS})."
        screen = J((yield (text, "read_phone_screen", {})))
        if not screen.get("empty") and not screen.get("error"):
            return " / ".join(screen.get("visible_text", [])[:3])
    return "화면 확인 실패"


def _todos(items: list[str], done: bool = False) -> dict[str, Any]:
    return {"todos": [{"content": c, "status": "completed" if done else ("in_progress" if i == 0 else "pending")}
                      for i, c in enumerate(items)]}


def _exam_for(cal: dict[str, Any], subject: str) -> dict[str, Any]:
    return next((e for e in cal.get("exams", []) if e["subject"] == subject), {"date": "2099-12-31"})


def _sheet_flow(ev: dict[str, Any], profile: dict[str, Any], at: str) -> Gen:
    f = ev["file"]
    sheet = J((yield ("새 채점지가 도착했습니다. 내용을 읽습니다.", "read_graded_sheet", {"file": f})))
    if sheet.get("error"):
        yield (f"채점지를 읽지 못했습니다: {sheet['error']}", None, None)
        return
    student = sheet["student"]
    prev = J((yield ("이미 처리한 채점지인지 이전 상태를 확인합니다.", "get_previous_state", {"student": student})))
    seen = next((s for s in prev.get("processed_sheets", []) if s["hash"] == sheet["content_hash"]), None)
    if seen:
        reason = f"같은 내용의 채점지(해시 {sheet['content_hash']})를 {seen['at']}에 이미 처리함 — 새 정보 없음"
        yield (reason, "record_decision", {"student": student, "action": "no_action", "reason": reason,
                                           "evidence": [f"{f} hash={sheet['content_hash']}"], "sheet_file": f})
        yield (f"개입 없음: {reason}", None, None)
        return
    hist = J((yield (f"{student}의 학습 기록을 봅니다.", "get_learning_history", {"student": student})))
    prefs = profile["preferences"]
    gaps, slips = analyse(sheet, hist, prefs.get("student_styles", {}).get(student, []))
    evidence = [f"{Path(f).name} {i['no']}번 {i['concept']}: {i.get('wrong_type')} ({i.get('note', '')})"
                for i in sheet["items"] if not i["correct"]]
    if not gaps:
        slip_txt = ", ".join(f"{s['concept']} {[i['no'] for i in s['items']]}번" + (" (이미 해결된 개념)" if s["resolved"] else "")
                             for s in slips)
        reason = (f"개념 빈틈 없음. 단순 실수만 있음: {slip_txt} — 수업을 잡지 않음" if slips
                  else "틀린 문항 없음 — 개입할 이유 없음")
        yield (reason, "record_decision", {"student": student, "action": "light_note" if slips else "no_action",
                                           "reason": reason, "evidence": evidence, "sheet_file": f})
        yield (f"개입 없음: {reason}", None, None)
        return

    today = _d(at)
    cal = J((yield ("시험 날짜와 비는 시간을 확인합니다.", "read_calendar",
                    {"date_from": today.isoformat(), "date_to": (today + timedelta(days=20)).isoformat()})))
    exam = _exam_for(cal, sheet["subject"])
    days = (_d(exam["date"]) - today).days
    urgent = days <= URGENT_DAYS
    not_before = at if urgent else (today + timedelta(days=2)).isoformat()
    slot = pick_slot(cal, not_before, exam["date"], prefs.get("no_session_days", []))
    repeated = any(g["repeated"] for g in gaps)
    rule = prefs.get("contact_parents", "repeated_only")
    contact = rule == "always" or (rule == "repeated_only" and repeated)
    steps = ["오답 분석과 설명 방식 결정", "워크시트 초안 (worksheet-writer)", "복습 계획 문서 저장",
             "복습 시간 캘린더 제안 (승인)"] + (["학부모 안내 문자 준비 (승인, 보내기 전 정지)"] if contact else []) + ["보고"]
    yield (f"개념 빈틈 {len(gaps)}개를 찾았습니다. 계획을 적습니다.", "write_todos", _todos(steps))

    max_p = int(prefs.get("max_review_problems", 10))
    brief = {"student": student, "max_problems": max_p, "evidence": evidence,
             "concepts": [{"concept": g["concept"], "style": g["style"], "why_style": g["why_style"],
                           "wrong_items": g["nos"]} for g in gaps]}
    ws = (yield ("워크시트 초안을 worksheet-writer 하위 에이전트에게 맡깁니다.", "task",
                 {"description": WRITER_MARK + " " + json.dumps(brief, ensure_ascii=False),
                  "subagent_type": "worksheet-writer"})).content
    slot_txt = f"{slot['start'].replace('T', ' ')}~{slot['end'][11:]} ({WEEKDAYS[_d(slot['start']).weekday()]})" \
        if slot else "시험 전 가능한 시간 없음 — 선생님 확인 필요"
    hist_lines = [f"{c}: 이전 오답 {h['wrong_before']}회, 시도한 방식 {[t['style'] + '→' + t['result'] for t in h['tried_styles']]}, "
                  f"해결={h['resolved']}" for c, h in hist.get("concepts", {}).items()]
    md = [f"# {student} 복습 계획 ({sheet['subject']}, {sheet['test']})", "",
          f"- 목표: {profile['user']['goal']}",
          f"- 시험: {exam.get('label', '')} {exam['date']} (D-{days}{', 긴급' if urgent else ''})",
          f"- 제안 시간: {slot_txt} · 승인 대기", "", "## 판단 요약"]
    md += [f"- **{g['concept']}** {g['nos']}번 — 개념 빈틈{' (복습 후 반복)' if g['repeated'] else ' (새로 드러남)'} · "
           f"설명 방식: **{g['style']}** — {g['why_style']}" for g in gaps]
    md += [f"- {s['concept']} {[i['no'] for i in s['items']]}번 — 단순 실수, 수업 없이 메모만" for s in slips]
    md += ["", "## 복습 워크시트 (초안)", ws, "", "## 근거", "채점지:"] + [f"- {e}" for e in evidence]
    md += ["학습 기록:"] + ([f"- {h}" for h in hist_lines] or ["- 기록 없음"])
    plan = J((yield ("선생님이 바로 쓸 복습 계획을 저장합니다.", "write_review_plan",
                     {"student": student, "kind": "plan", "markdown": "\n".join(md)})))
    plan_path = plan.get("path", "")
    reason = "; ".join(f"{g['concept']} 개념 빈틈{'(복습 후 반복 → 방식 변경)' if g['repeated'] else ''}" for g in gaps)
    dec = J((yield (f"판단을 기록합니다: {reason}", "record_decision",
                    {"student": student, "action": "propose", "reason": reason, "evidence": evidence, "sheet_file": f,
                     "concepts": [g["concept"] for g in gaps], "problem_ids": [n for g in gaps for n in g["nos"]],
                     "method": ", ".join(f"{g['concept']}={g['style']}" for g in gaps), "plan_file": plan_path})))
    pid = dec.get("proposal_id", "")
    done, held = [f"복습 계획 저장: {plan_path}"], []
    if slot is None:
        held.append("복습 시간: 시험 전 가능한 시간이 없어 캘린더 제안을 하지 않음")
    else:
        title = f"복습: {student} {', '.join(g['concept'] for g in gaps)}"
        note = f"방식: {brief['concepts'][0]['style']} · 계획 문서 {Path(plan_path).name}"
        r = yield (f"{slot_txt}에 복습 시간을 넣겠습니다. 선생님 승인을 요청합니다.", "add_calendar_event",
                   {"proposal_id": pid, "title": title, "start": slot["start"], "end": slot["end"], "note": note})
        if (why := _rejected(r)) is not None:
            held.append(f"복습 일정 보류 — 보류 사유: {why} (안내 문자도 준비하지 않음, 새 정보 없이 다시 제안하지 않음)")
        elif (err := _failed(r)) is not None:
            held.append(f"캘린더 저장 안 됨 — {err}")
        else:
            screen = yield from _verify("캘린더 저장")
            done.append(f"캘린더에 복습 시간 추가 {slot_txt} (화면: {screen})")
            if contact:
                g0 = gaps[0]
                body = (f"[데모 학원] {student} 학부모님, 안녕하세요. {student}가 '{g0['concept']}'"
                        + ("을(를) 지난 복습 뒤에도 다시 어려워해서 설명 방식을 "
                           f"'{g0['style']}'(으)로 바꿔" if g0["repeated"] else f"에서 빈틈이 보여 '{g0['style']}' 방식으로")
                        + f" {slot_txt}에 복습 시간을 잡았습니다. 시험({exam['date']}) 전까지 함께 챙기겠습니다.")
                label = hist.get("parent_label", f"{student} 학부모")
                r = yield ("프로필 연락 기준에 맞아 학부모 안내 문자를 준비합니다 (보내기 직전까지만).", "prepare_message",
                           {"proposal_id": pid, "to_label": label, "body": body})
                if (why := _rejected(r)) is not None:
                    held.append(f"학부모 문자 보류 — 보류 사유: {why}")
                elif (err := _failed(r)) is not None:
                    held.append(f"문자 작성 실패 — {err}")
                else:
                    screen = yield from _verify("문자 작성 화면")
                    done.append(f"학부모 안내 문자 작성 화면까지 준비 — 보내기는 누르지 않음 (화면: {screen})")
    if not contact:
        done.append(f"학부모 연락 안 함: 프로필 기준({rule})에 해당하지 않음")
    yield ("계획 항목을 정리합니다.", "write_todos", _todos(steps, done=True))
    yield (_report(f"{student} 채점지: 개입함 ({reason})", done, held), None, None)


def _report(head: str, done: list[str], held: list[str]) -> str:
    lines = [f"## {head} (스크립트 가짜 모델 실행)", "", "### 한 일"] + ([f"- {d}" for d in done] or ["- 없음"])
    lines += ["", "### 보류한 일"] + ([f"- {h}" for h in held] or ["- 없음"])
    lines += ["", "문자는 하나도 발송하지 않았습니다. 준비된 문자는 선생님이 확인 후 직접 보내 주세요."]
    return "\n".join(lines)


def _regrade_flow(ev: dict[str, Any], profile: dict[str, Any], at: str) -> Gen:
    f, no = ev["file"], int(ev["no"])
    prev = J((yield ("채점 정정이 들어왔습니다. 이 문항으로 만든 제안이 있는지 확인합니다.", "get_previous_state", {"student": ""})))
    sheet = J((yield ("정정이 반영된 채점지를 다시 읽습니다.", "read_graded_sheet", {"file": f})))
    props = [p for p in prev.get("proposals", []) if Path(p["sheet_file"]).name == Path(f).name
             and p["status"] in ("proposed", "scheduled", "held") and no in p["problem_ids"]]
    student = sheet.get("student", "")
    if not props:
        reason = f"{no}번 정정과 관련된 진행 중 제안 없음 — 개입할 이유 없음"
        yield (reason, "record_decision", {"student": student, "action": "no_action", "reason": reason})
        yield (f"개입 없음: {reason}", None, None)
        return
    p = props[0]
    remaining = [i["no"] for i in sheet["items"] if i["no"] in p["problem_ids"] and not i["correct"]]
    if remaining:
        reason = f"{no}번은 정정됐지만 {remaining}번 개념 빈틈이 남아 제안 {p['id']} 유지"
        yield (reason, "record_decision", {"student": student, "action": "keep", "reason": reason, "proposal_id": p["id"]})
        yield (f"개입 없음: {reason}", None, None)
        return
    events = [e for e in p["calendar_events"] if e["status"] == "on_phone"]
    steps = ["제안 철회 메모 저장", "철회 기록"] + (["캘린더 복습 시간 삭제 제안 (승인)"] if events else []) + ["보고"]
    yield ("제안의 근거가 사라졌습니다. 철회 계획을 적습니다.", "write_todos", _todos(steps))
    reason = f"{no}번 채점 오류 정정({ev.get('note', '')})으로 '{', '.join(p['concepts'])}' 개념 빈틈의 근거가 사라짐"
    md = (f"# {student} 복습 제안 {p['id']} 철회\n\n- 이유: {reason}\n- 원래 근거: {p['reason']} (문항 {p['problem_ids']})\n"
          f"- 원래 계획: {p.get('plan_file', '')}\n- 처리: 제안 철회"
          + (f", 캘린더 일정 {', '.join(e['event_id'] + ' ' + e['start'] for e in events)} 삭제 제안" if events else ""))
    w = J((yield ("철회 메모를 저장합니다.", "write_review_plan", {"student": student, "kind": "withdrawal", "markdown": md})))
    yield (reason, "record_decision", {"student": student, "action": "withdraw", "reason": reason,
                                       "evidence": [f"{Path(f).name} {no}번 정정: {ev.get('note', '')}"],
                                       "proposal_id": p["id"]})
    done, held = [f"제안 {p['id']} 철회, 메모 {w.get('path', '')}"], []
    for e in events:
        r = yield (f"이미 넣은 복습 일정 {e['start']}의 삭제를 제안합니다 (승인 필요).", "remove_calendar_event",
                   {"event_id": e["event_id"], "reason": reason})
        if (why := _rejected(r)) is not None:
            held.append(f"일정 {e['event_id']} 삭제 보류 — 보류 사유: {why}")
        elif (err := _failed(r)) is not None:
            held.append(f"일정 {e['event_id']} 자동 삭제 안 됨 — {err} (선생님이 캘린더 앱에서 직접 삭제)")
        else:
            screen = yield from _verify("일정 삭제")
            done.append(f"캘린더 일정 {e['event_id']} 삭제 (화면: {screen})")
    yield ("계획 항목을 정리합니다.", "write_todos", _todos(steps, done=True))
    yield (_report(f"{student} 채점 정정: 제안 철회", done, held), None, None)


def _exam_flow(ev: dict[str, Any], profile: dict[str, Any], at: str) -> Gen:
    prev = J((yield ("시험 날짜가 바뀌었습니다. 이미 잡은 복습 시간을 확인합니다.", "get_previous_state", {"student": ""})))
    today = _d(at)
    cal = J((yield ("바뀐 시험 날짜와 비는 시간을 봅니다.", "read_calendar",
                    {"date_from": today.isoformat(), "date_to": (today + timedelta(days=20)).isoformat()})))
    exam = _exam_for(cal, ev["subject"])
    late = [(p, e) for p in prev.get("proposals", []) if p["subject"] == ev["subject"] and p["status"] == "scheduled"
            for e in p["calendar_events"] if e["status"] == "on_phone" and e["start"][:10] >= exam["date"]]
    if not late:
        reason = f"{ev['subject']} 시험 {exam['date']}로 변경 — 잡힌 복습 시간이 모두 시험 전이라 바꿀 것 없음"
        yield (reason, "record_decision", {"student": "전체", "action": "no_action", "reason": reason})
        yield (f"개입 없음: {reason}", None, None)
        return
    yield ("시험 뒤로 밀린 복습 시간을 다시 잡는 계획을 적습니다.", "write_todos",
           _todos(["새 시간 찾기 (긴급)", "새 복습 시간 추가 (승인)", "옛 일정 삭제 (승인)", "보고"]))
    done, held = [], []
    for p, e in late:
        slot = pick_slot(cal, at, exam["date"], profile["preferences"].get("no_session_days", []), e["event_id"])
        if slot is None:
            reason = f"시험이 {exam['date']}로 앞당겨져 {e['start']} 복습이 시험 뒤가 됐지만 그 전에 빈 시간이 없음"
            yield (reason, "record_decision", {"student": p["student"], "action": "keep", "reason": reason,
                                               "proposal_id": p["id"]})
            held.append(f"{p['student']}: {reason} — 선생님 일정 조정 필요")
            continue
        days = (_d(exam["date"]) - today).days
        reason = (f"{ev['subject']} 시험이 {exam.get('changed_from', '?')} → {exam['date']}(D-{days})로 앞당겨져 "
                  f"{e['start']} 복습이 시험 뒤가 됨 → {slot['start']}로 우선 배치")
        yield (reason, "record_decision", {"student": p["student"], "action": "reslot", "reason": reason,
                                           "evidence": [ev.get("note", "")], "proposal_id": p["id"]})
        r = yield ("새 복습 시간을 넣겠습니다 (승인 필요).", "add_calendar_event",
                   {"proposal_id": p["id"], "title": e["title"], "start": slot["start"], "end": slot["end"],
                    "note": f"시험 일정 변경으로 앞당김 (원래 {e['start']})"})
        if (why := _rejected(r)) is not None:
            held.append(f"{p['student']}: 새 시간 보류 — 보류 사유: {why} (옛 일정도 그대로 둠)")
            continue
        if (err := _failed(r)) is not None:
            held.append(f"{p['student']}: 새 시간 저장 안 됨 — {err}")
            continue
        screen = yield from _verify("새 일정")
        done.append(f"{p['student']}: 복습 시간 {slot['start']} 추가 (화면: {screen})")
        r = yield ("시험 뒤로 밀린 옛 일정의 삭제를 제안합니다 (승인 필요).", "remove_calendar_event",
                   {"event_id": e["event_id"], "reason": reason})
        if (why := _rejected(r)) is not None:
            held.append(f"{p['student']}: 옛 일정 삭제 보류 — 보류 사유: {why}")
        elif (err := _failed(r)) is not None:
            held.append(f"{p['student']}: 옛 일정 자동 삭제 안 됨 — {err}")
        else:
            screen = yield from _verify("옛 일정 삭제")
            done.append(f"{p['student']}: 옛 일정 {e['start']} 삭제 (화면: {screen})")
    yield ("계획 항목을 정리합니다.", "write_todos",
           _todos(["새 시간 찾기 (긴급)", "새 복습 시간 추가 (승인)", "옛 일정 삭제 (승인)", "보고"], done=True))
    yield (_report(f"{ev['subject']} 시험 날짜 변경: 우선순위 재배치", done, held), None, None)


def _check_flow(ev: dict[str, Any], profile: dict[str, Any], at: str) -> Gen:
    prev = J((yield ("정기 점검입니다. 이미 한 일과 보류된 일을 확인합니다.", "get_previous_state", {"student": ""})))
    held = [p for p in prev.get("proposals", []) if p["status"] == "held"]
    sheets = prev.get("processed_sheets", [])
    fresh = [p for p in held if any(s["student"] == p["student"] and s["at"] > p["created_at"] for s in sheets)]
    sched = [p for p in prev.get("proposals", []) if p["status"] == "scheduled"]
    parts = [f"보류 {len(held)}건(" + "; ".join(f"{p['student']}: {p['hold_reason']}" for p in held) + ")은 새 정보가 없어 다시 제안하지 않음"
             if held else "보류된 제안 없음", f"예정된 복습 {len(sched)}건은 그대로"]
    if fresh:
        parts.append(f"새 정보가 있는 보류 {len(fresh)}건은 다음 채점지 이벤트에서 다시 판단")
    reason = "21시 점검: " + ", ".join(parts)
    yield (reason, "record_decision", {"student": "전체", "action": "no_action", "reason": reason})
    yield (f"개입 없음: {reason}", None, None)


def _opinions_flow(ev: dict[str, Any], profile: dict[str, Any], at: str) -> Gen:
    student = ev.get("student", "")
    options = ev.get("options") or {}
    prev = J((yield ("선생님이 여러 AI 비서의 의견을 물었습니다. 이전 기록과 비서 통계를 봅니다.", "get_previous_state",
                     {"student": student})))
    hist = J((yield (f"{student}의 학습 기록을 봅니다.", "get_learning_history", {"student": student}))) if student else {}
    prefs = profile.get("preferences", {})
    order = prefs.get("student_styles", {}).get(student, [])
    concept = ev.get("concept", "")
    h = hist.get("concepts", {}).get(concept, {})
    tried = [f"{t['style']}({t['result']})" for t in h.get("tried_styles", [])]
    context = (f"개념 '{concept}': 이전 오답 {h.get('wrong_before', 0)}회, 써 본 설명 방식 {tried or '없음'}, "
               f"학생 선호 순서 {order}, 복습 문제 상한 {prefs.get('max_review_problems', 10)}개")
    steps = ["맥락 확인 (학습 기록·선호)", "비서들에게 질문 (승인)", "도착 순서로 답 받기 · 종합의견", "선생님 결정 (승인)",
             "결정 기록", "보고"]
    yield ("비서들에게 물어볼 계획을 적습니다.", "write_todos", _todos(steps))
    r = yield ("질문과 받을 비서를 보여 드리고 승인을 요청합니다 (승인 전에는 아무것도 보내지 않음).", "ask_assistants",
               {"question": ev.get("question", ""), "options": options, "category": ev.get("category", ""),
                "student": student, "context": context})
    if (why := _rejected(r)) is not None:
        yield (f"질문 보류: {why}", "record_decision",
               {"student": student, "action": "decline", "reason": f"비서들에게 묻기 보류 — {why}"})
        yield ("계획 항목을 정리합니다.", "write_todos", _todos(steps, done=True))
        yield (_report(f"{student} 의견 묻기: 보내지 않음", [], [f"비서 질문 보류 — 보류 사유: {why} (아무것도 보내지 않음)"]),
               None, None)
        return
    res = J(r)
    if res.get("error"):
        yield (f"비서들에게 묻지 못했습니다: {res['error']}", None, None)
        return
    syn = res.get("synthesis", {})
    rec = res.get("recommended") or next(iter(options), "mixed")
    arrival = ", ".join(f"{a['order']}. {a['label']} {a['seconds']}초" for a in res.get("answers", []))
    d = yield (f"종합의견: {syn.get('conclusion', '')} → 선생님 결정을 요청합니다 (추천 {rec}).", "decide_opinion",
               {"panel_id": res["panel_id"], "choice": rec, "options": options,
                "reason": syn.get("recommendation", "")})
    done = [f"도착 순서: {arrival}", f"종합의견: {syn.get('conclusion', '')}", f"문서: {res.get('files', {}).get('md', '')}"]
    held = [f"시간 초과: {', '.join(res['timed_out'])}"] if res.get("timed_out") else []
    if (why := _rejected(d)) is not None:
        yield ("거절을 기록합니다.", "record_decision",
               {"student": student, "action": "decline", "reason": f"종합의견 거절 — {why}",
                "evidence": syn.get("evidence", [])})
        held.append(f"어느 안도 채택하지 않음 — 사유: {why}")
    else:
        dec = J(d)
        choice = dec.get("choice", rec)
        yield (f"선생님이 {choice}을(를) 골랐습니다. 결정을 기록합니다.", "record_decision",
               {"student": student, "action": "adopt", "reason": f"비서 의견 종합 후 선생님 선택: {choice} "
                f"({options.get(choice, '두 안 병행')})", "evidence": syn.get("evidence", [])})
        done.append(f"선생님 선택: {choice} · 비서별 반영 {dec.get('adoption', {})}")
    yield ("계획 항목을 정리합니다.", "write_todos", _todos(steps, done=True))
    yield (_report(f"{student} 의견 묻기 ({ev.get('category', '')})", done, held), None, None)


def _writer_flow(brief: dict[str, Any]) -> Gen:
    banks = {}
    for c in brief["concepts"]:
        banks[c["concept"]] = J((yield (f"'{c['concept']}' 문제를 찾습니다.", "get_problem_bank", {"concept": c["concept"]})))
    max_p = int(brief.get("max_problems", 10))
    pools = {c["concept"]: list(banks[c["concept"]].get("problems", [])) for c in brief["concepts"]}
    chosen: list[tuple[str, dict]] = []
    while len(chosen) < max_p and any(pools.values()):
        for concept, pool in pools.items():
            if pool and len(chosen) < max_p:
                chosen.append((concept, pool.pop(0)))
    out = []
    for c in brief["concepts"]:
        note = banks[c["concept"]].get("explanations", {}).get(c["style"], "")
        out += [f"### 개념 설명 — {c['concept']} ({c['style']})", note, f"_이 방식을 고른 이유: {c['why_style']}_", ""]
    out += ["### 문제"] + [f"{i}. [{concept}] {p['text']}" for i, (concept, p) in enumerate(chosen, 1)]
    out += ["", "### 정답"] + [f"{i}. {p['answer']}" for i, (_, p) in enumerate(chosen, 1)]
    yield ("\n".join(out), None, None)


FLOWS = {"graded_sheet_arrived": _sheet_flow, "regrade_corrected": _regrade_flow,
         "exam_date_changed": _exam_flow, "exam_date_announced": _exam_flow, "scheduled_check": _check_flow,
         "ask_opinions": _opinions_flow}


def _between(text: str, tag: str) -> Any:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    return json.loads(m.group(1)) if m else None


def _start(text: str) -> Gen:
    if WRITER_MARK in text:
        return _writer_flow(json.loads(text.split(WRITER_MARK, 1)[1]))
    event = _between(text, "event") or {}
    profile = _between(text, "profile") or {"preferences": {}, "user": {"goal": ""}}
    m = re.search(r"지금 시각:\s*([0-9T:-]+)", text)
    at = m.group(1) if m else event.get("at", "2026-12-14T17:00")
    flow = FLOWS.get(event.get("type"))
    if flow is None:
        def unknown() -> Gen:
            yield (f"개입 없음: 처리할 수 없는 이벤트 유형 {event.get('type')!r}", None, None)
        return unknown()
    return flow(event, profile, at)


def next_step(messages: list[BaseMessage]) -> AIMessage:
    human = next((m for m in messages if isinstance(m, HumanMessage)), None)
    text = human.content if human and isinstance(human.content, str) else ""
    results = [m for m in messages if isinstance(m, ToolMessage)]
    gen = _start(text)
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
