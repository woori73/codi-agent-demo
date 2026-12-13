import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from codi_demo.approval import ApprovalDecision, AutoApprover, AutoRejecter, InteractiveApprover, normalize_answer
from codi_demo.fake_model import ScriptedDemoChatModel, judge, next_step
from codi_demo.phone import FakePhoneDriver
from codi_demo.tools import DemoContext, build_tools, parse_local_datetime
from codi_demo.trace import RunTrace


@pytest.fixture
def ctx(dataset):
    return DemoContext(dataset, FakePhoneDriver(), RunTrace("t", {}))


def tools_by_name(ctx):
    return {t.name: t for t in build_tools(ctx)}


# --- tools ----------------------------------------------------------------------------

def test_tool_set_has_no_send_tool(ctx):
    # given the agent's tools / when / then
    names = set(tools_by_name(ctx))
    assert names == {"check_absences", "read_phone_screen", "add_calendar_event", "prepare_message",
                     "record_decision"}
    assert not any("send" in n for n in names)


def test_check_absences_tool_reads_data_and_logs(ctx):
    # given / when
    out = json.loads(tools_by_name(ctx)["check_absences"].invoke({"date": "2026-12-15"}))
    # then
    assert out["absent"][0]["student"] == "학생A"
    assert ctx.trace.events[0]["tool"] == "check_absences"


def test_add_calendar_event_tool_saves_on_fake_phone(ctx):
    # given / when
    out = json.loads(tools_by_name(ctx)["add_calendar_event"].invoke(
        {"title": "보강: 학생A", "start": "2026-12-20T14:00", "end": "2026-12-20T15:30", "note": "n"}))
    # then
    assert out["saved"] is True and ctx.phone.calendar[0]["begin"].hour == 14


def test_add_calendar_event_tool_rejects_bad_times(ctx):
    # given end before start / when
    out = json.loads(tools_by_name(ctx)["add_calendar_event"].invoke(
        {"title": "t", "start": "2026-12-20T15:00", "end": "2026-12-20T14:00", "note": ""}))
    # then
    assert "error" in out and ctx.trace.events[-1]["ok"] is False


def test_prepare_message_tool_uses_label_and_never_sends(ctx):
    # given / when
    out = json.loads(tools_by_name(ctx)["prepare_message"].invoke({"to_label": "학생A 학부모", "body": "안내"}))
    # then
    assert out["sent"] is False and out["to_number_fake"] == "010-0000-0001"
    assert ctx.phone.sent == []


def test_prepare_message_tool_refuses_unknown_label(ctx):
    # given / when
    out = json.loads(tools_by_name(ctx)["prepare_message"].invoke({"to_label": "012-3456-7890", "body": "x"}))
    # then
    assert "unknown parent label" in out["error"] and ctx.phone.drafts == []


def test_prepare_message_tool_refuses_non_fake_number_in_data(ctx):
    # given tampered data with a real-looking number
    ctx.dataset.raw["students"][0]["parent_phone"] = "012-3456-7890"
    # when
    out = json.loads(tools_by_name(ctx)["prepare_message"].invoke({"to_label": "학생A 학부모", "body": "x"}))
    # then
    assert "UnsafeRecipientError" in out["error"] and ctx.phone.drafts == []


def test_read_phone_screen_tool_redacts_foreign_text(ctx):
    # given a screen with private content next to our event
    tools = tools_by_name(ctx)
    tools["add_calendar_event"].invoke(
        {"title": "보강: 학생A", "start": "2026-12-20T14:00", "end": "2026-12-20T15:30", "note": "메모"})
    from codi_demo.phone import UiNode
    ctx.phone.screen.append(UiNode(text="개인 일정: 병원 012-9999-8888"))
    # when
    out = json.loads(tools["read_phone_screen"].invoke({}))
    # then the model and the log both see only our text
    assert "보강: 학생A" in out["visible_text"]
    assert not any("병원" in t for t in out["visible_text"])
    assert out["redacted_items"] >= 1
    assert "병원" not in json.dumps(ctx.trace.events, ensure_ascii=False)


def test_record_decision_tool_writes_to_trace(ctx):
    # given / when
    tools_by_name(ctx)["record_decision"].invoke({"student": "학생A", "makeup_needed": False, "reason": "r"})
    # then
    assert ctx.trace.summary()["decisions"] == [{"student": "학생A", "makeup_needed": False, "reason": "r"}]


def test_parse_local_datetime_defaults_to_kst():
    # given / when / then
    assert parse_local_datetime("2026-12-20T14:00").utcoffset().total_seconds() == 9 * 3600
    assert parse_local_datetime("2026-12-20T14:00+00:00").utcoffset().total_seconds() == 0


# --- fake model -----------------------------------------------------------------------

@pytest.mark.parametrize("student,expected", [
    ({"already_made_up": True, "lesson_matters": True, "excused": True, "missed_lesson": "x", "note": ""}, False),
    ({"already_made_up": False, "lesson_matters": False, "excused": True, "missed_lesson": "자율", "note": ""}, False),
    ({"already_made_up": False, "lesson_matters": True, "excused": False, "missed_lesson": "시험", "note": ""}, True),
])
def test_judge_rule(student, expected):
    # given a student / when judged / then
    assert judge(student)[0] is expected


def test_next_step_starts_with_check_absences_for_requested_date():
    # given only the user's request / when
    msg = next_step([HumanMessage("2026-12-15 출결 확인")])
    # then
    assert msg.tool_calls[0]["name"] == "check_absences"
    assert msg.tool_calls[0]["args"] == {"date": "2026-12-15"}


def test_next_step_retries_screen_read_when_empty(dataset):
    # given a history up to a first empty screen read
    history = [HumanMessage("2026-12-15")]
    results = [
        json.dumps(dataset.absences("2026-12-15"), ensure_ascii=False),
        '{"recorded": true}',
        '{"saved": true}',
        '{"visible_text": [], "empty": true}',
    ]
    for r in results:
        ai = next_step(history)
        history += [ai, ToolMessage(r, tool_call_id=ai.tool_calls[0]["id"], name=ai.tool_calls[0]["name"])]
    # when
    nxt = next_step(history)
    # then it reads the screen again
    assert nxt.tool_calls[0]["name"] == "read_phone_screen" and "다시" in nxt.content


def test_fake_model_binds_tools_and_generates():
    # given / when
    model = ScriptedDemoChatModel().bind_tools([])
    out = model.invoke([HumanMessage("2026-12-19")])
    # then
    assert isinstance(out, AIMessage) and out.tool_calls[0]["name"] == "check_absences"


# --- approvers ------------------------------------------------------------------------

def test_approval_decision_to_hitl():
    # given / when / then
    assert ApprovalDecision(True).to_hitl() == {"type": "approve"}
    rej = ApprovalDecision(False, "상담 후").to_hitl()
    assert rej["type"] == "reject" and "보류 사유: 상담 후" in rej["message"]


def test_auto_approvers():
    # given / when / then
    assert AutoApprover().decide("t", {}).approved is True
    assert AutoRejecter("이유").decide("t", {}) == ApprovalDecision(False, "이유")


def test_interactive_approver_yes_and_no_with_required_reason():
    # given scripted keyboard input: approve, then reject with an empty reason first
    answers = iter(["y", "n", "", "학부모 통화 후 결정"])
    shown = []
    approver = InteractiveApprover(input_fn=lambda q: next(answers), print_fn=lambda *a: shown.append(a))
    # when
    first = approver.decide("add_calendar_event", {"title": "보강"})
    second = approver.decide("prepare_message", {"to_label": "x"})
    # then the tool name and args were shown, and the reason was required
    assert first.approved is True
    assert second == ApprovalDecision(False, "학부모 통화 후 결정")
    assert any("add_calendar_event" in str(s) for s in shown)


def test_normalize_answer_strips_invisible_characters():
    # given answers carrying a BOM, zero-width space and CR from piped input
    raw = ["\ufeffy", "y\u200b", " Y\r", "\ufeff네"]
    # when
    result = [normalize_answer(r) for r in raw]
    # then all read as a plain yes
    assert result == ["y", "y", "y", "네"]


def test_interactive_approver_accepts_bom_prefixed_yes_without_memo_prompt():
    # given a piped "y" with an invisible BOM in front
    questions = []
    answers = iter(["\ufeffy"])
    approver = InteractiveApprover(input_fn=lambda q: (questions.append(q), next(answers))[1], print_fn=lambda *a: None)
    # when
    decision = approver.decide("add_calendar_event", {"title": "보강"})
    # then it is approved and only one question was asked
    assert decision.approved is True
    assert len(questions) == 1


def test_interactive_approver_reasks_on_unclear_answer_instead_of_rejecting():
    # given an unclear answer first, then yes
    answers = iter(["?", "y"])
    shown = []
    approver = InteractiveApprover(input_fn=lambda q: next(answers), print_fn=lambda *a: shown.append(a))
    # when
    decision = approver.decide("prepare_message", {"to_label": "x"})
    # then it asked again and approved, not rejected
    assert decision.approved is True
    assert any("y 또는 n" in str(s) for s in shown)
