import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from codi_demo.agent import _on_reject, apply_world_change, langsmith_meta
from codi_demo.approval import ApprovalDecision, AutoApprover, AutoRejecter, InteractiveApprover, normalize_answer
from codi_demo.fake_model import WRITER_MARK, ScriptedDemoChatModel, analyse, next_step, pick_slot
from codi_demo.phone import FakePhoneDriver, FlakyScreenDriver
from codi_demo.state import StateStore
from codi_demo.tools import DemoContext, build_tools, build_writer_tools, parse_local_datetime
from codi_demo.trace import RunTrace

SHEET_A = "data/sheets/A_2026-12-14_english.json"
SHEET_C = "data/sheets/C_2026-12-14_math.json"


@pytest.fixture
def ctx(workspace, tmp_path):
    return DemoContext(workspace, FakePhoneDriver(), RunTrace("t", {}), StateStore(), tmp_path / "out",
                       now="2026-12-14T17:00")


def tools_by_name(ctx):
    return {t.name: t for t in build_tools(ctx)}


def call(ctx, name, **args):
    return json.loads(tools_by_name(ctx)[name].invoke(args))


def propose(ctx, sheet=SHEET_C, problem_ids=(7,)):
    return call(ctx, "record_decision", student="학생C", action="propose", reason="r", sheet_file=sheet,
                concepts=["인수분해 공식"], problem_ids=list(problem_ids))["proposal_id"]


# --- tools ----------------------------------------------------------------------------

def test_tool_set_has_no_send_tool(ctx):
    # given the agent's tools / when / then
    names = set(tools_by_name(ctx))
    assert names == {"read_graded_sheet", "get_learning_history", "get_previous_state", "read_calendar",
                     "read_phone_screen", "write_review_plan", "record_decision", "add_calendar_event",
                     "remove_calendar_event", "prepare_message", "ask_assistants", "decide_opinion"}
    assert not any("send" in n for n in names)


def test_writer_subagent_only_reads_problem_bank(ctx):
    # given / when
    tools = build_writer_tools(ctx)
    out = json.loads(tools[0].invoke({"concept": "수동태"}))
    # then
    assert [t.name for t in tools] == ["get_problem_bank"]
    assert out["found"] is True and ctx.trace.events[-1]["tool"] == "get_problem_bank"


def test_read_graded_sheet_returns_items_and_hash(ctx):
    # given / when
    out = call(ctx, "read_graded_sheet", file=SHEET_A)
    # then
    assert out["student"] == "학생A" and len(out["content_hash"]) == 16
    assert any(i["no"] == 4 and not i["correct"] for i in out["items"])
    assert ctx.trace.events[0]["tool"] == "read_graded_sheet"


def test_read_graded_sheet_applies_regrade(ctx):
    # given a regrade for problem 7
    apply_world_change(ctx, {"type": "regrade_corrected", "file": SHEET_C, "no": 7, "now_correct": True,
                             "note": "채점 오류", "at": "2026-12-15T09:00"})
    # when
    out = call(ctx, "read_graded_sheet", file=SHEET_C)
    # then the item is now correct and the correction is listed
    item = next(i for i in out["items"] if i["no"] == 7)
    assert item["correct"] is True and "채점 정정" in item["regraded"]
    assert out["corrections"][0]["no"] == 7


def test_read_graded_sheet_error_for_missing_file(ctx):
    # given / when / then
    assert "error" in call(ctx, "read_graded_sheet", file="data/sheets/none.json")


def test_record_decision_no_action_marks_sheet_processed(ctx):
    # given / when
    call(ctx, "record_decision", student="학생A", action="no_action", reason="새 정보 없음", sheet_file=SHEET_A)
    state = call(ctx, "get_previous_state", student="학생A")
    # then
    assert len(state["processed_sheets"]) == 1 and state["proposals"] == []
    assert ctx.trace.summary()["triggers"][0]["decisions"][0]["action"] == "no_action"


def test_record_decision_propose_returns_id_and_rejects_bad_action(ctx):
    # given / when
    pid = propose(ctx)
    bad = call(ctx, "record_decision", student="학생C", action="maybe", reason="r")
    # then
    assert pid == "P-1" and ctx.state.proposal(pid)["subject"] == "수학"
    assert "action must be one of" in bad["error"]


def test_record_decision_withdraw_updates_status(ctx):
    # given a proposal / when withdrawn
    pid = propose(ctx)
    out = call(ctx, "record_decision", student="학생C", action="withdraw", reason="정정", proposal_id=pid)
    # then
    assert out["proposal_status"] == "withdrawn"


def test_read_calendar_filters_range_and_applies_exam_change(ctx):
    # given an exam date change and a booked session
    pid = propose(ctx)
    ctx.state.add_calendar_event(pid, "복습", "2026-12-19T10:00", "2026-12-19T11:00")
    apply_world_change(ctx, {"type": "exam_date_changed", "subject": "영어", "new_date": "2026-12-18",
                             "note": "앞당김", "at": "2026-12-15T09:00"})
    # when
    out = call(ctx, "read_calendar", date_from="2026-12-16", date_to="2026-12-19")
    # then
    assert all("2026-12-16" <= s["start"][:10] <= "2026-12-19" for s in out["session_slots"])
    assert out["codi_sessions"][0]["event_id"] == "E-1"
    english = next(e for e in out["exams"] if e["subject"] == "영어")
    assert english["date"] == "2026-12-18" and english["changed_from"] == "2026-12-28"
    assert "가상" in out["source"]


def test_add_calendar_event_saves_and_schedules_proposal(ctx):
    # given / when
    pid = propose(ctx)
    out = call(ctx, "add_calendar_event", proposal_id=pid, title="복습: 학생C", start="2026-12-19T10:00",
               end="2026-12-19T11:00", note="n")
    # then
    assert out["saved"] is True and out["event_id"] == "E-1"
    assert ctx.phone.calendar[0]["begin"].hour == 10 and ctx.state.proposal(pid)["status"] == "scheduled"


def test_add_calendar_event_refuses_withdrawn_proposal_and_bad_times(ctx):
    # given a withdrawn proposal
    pid = propose(ctx)
    ctx.state.update_proposal(pid, "w", status="withdrawn")
    # when
    out = call(ctx, "add_calendar_event", proposal_id=pid, title="t", start="2026-12-19T10:00",
               end="2026-12-19T11:00", note="")
    pid2 = propose(ctx)
    bad = call(ctx, "add_calendar_event", proposal_id=pid2, title="t", start="2026-12-19T11:00",
               end="2026-12-19T10:00", note="")
    # then
    assert "withdrawn" in out["error"] and "end must be after start" in bad["error"]
    assert ctx.phone.calendar == []


def test_remove_calendar_event_removes_from_fake_phone(ctx):
    # given an event on the phone
    pid = propose(ctx)
    call(ctx, "add_calendar_event", proposal_id=pid, title="복습: 학생C", start="2026-12-19T10:00",
         end="2026-12-19T11:00", note="n")
    # when
    out = call(ctx, "remove_calendar_event", event_id="E-1", reason="정정")
    again = call(ctx, "remove_calendar_event", event_id="E-1", reason="정정")
    # then
    assert out["removed"] is True and ctx.phone.calendar == []
    assert "removed" in again["error"]


def test_remove_calendar_event_left_to_teacher_when_backend_cannot_delete(ctx):
    # given a backend that uses the default (no automated deletion), like the ADB driver
    class NoDelete(FlakyScreenDriver):
        def remove_calendar_event(self, title, begin):
            return super(FlakyScreenDriver, self).remove_calendar_event(title, begin)
    ctx.phone = NoDelete(FakePhoneDriver(), empty_reads=0)
    pid = propose(ctx)
    call(ctx, "add_calendar_event", proposal_id=pid, title="복습", start="2026-12-19T10:00",
         end="2026-12-19T11:00", note="n")
    # when
    out = call(ctx, "remove_calendar_event", event_id="E-1", reason="정정")
    # then nothing was deleted and the teacher is asked to do it
    assert out["removed"] is False and out["status"] == "removal_left_to_teacher"
    assert len(ctx.phone.inner.calendar) == 1


def test_prepare_message_uses_label_and_never_sends(ctx):
    # given / when
    pid = propose(ctx)
    out = call(ctx, "prepare_message", proposal_id=pid, to_label="학생C 학부모", body="안내")
    # then
    assert out["sent"] is False and out["to_number_fake"] == "010-0000-0003"
    assert ctx.phone.sent == [] and ctx.state.data["messages"][0]["sent"] is False


def test_prepare_message_refuses_unknown_label_and_real_number(ctx):
    # given
    pid = propose(ctx)
    ctx.workspace.students["students"][0]["parent_phone"] = "012-3456-7890"
    # when
    unknown = call(ctx, "prepare_message", proposal_id=pid, to_label="012-3456-7890", body="x")
    real = call(ctx, "prepare_message", proposal_id=pid, to_label="학생A 학부모", body="x")
    # then
    assert "unknown parent label" in unknown["error"]
    assert "UnsafeRecipientError" in real["error"] and ctx.phone.drafts == []


def test_read_phone_screen_tool_redacts_foreign_text(ctx):
    # given a screen with private content next to our event
    pid = propose(ctx)
    call(ctx, "add_calendar_event", proposal_id=pid, title="복습: 학생C", start="2026-12-19T10:00",
         end="2026-12-19T11:00", note="메모")
    from codi_demo.phone import UiNode
    ctx.phone.screen.append(UiNode(text="개인 일정: 병원 012-9999-8888"))
    # when
    out = call(ctx, "read_phone_screen")
    # then the model and the log both see only our text
    assert "복습: 학생C" in out["visible_text"]
    assert not any("병원" in t for t in out["visible_text"]) and out["redacted_items"] >= 1
    assert "병원" not in json.dumps(ctx.trace.events, ensure_ascii=False)


def test_write_review_plan_writes_local_file(ctx):
    # given / when
    out = call(ctx, "write_review_plan", student="학생A", kind="plan", markdown="# 계획")
    bad = call(ctx, "write_review_plan", student="학생A", kind="email", markdown="x")
    # then
    files = list(ctx.out_dir.glob("*.md"))
    assert out["saved"] is True and files[0].name == "01_학생A_plan.md"
    assert "# 계획" in files[0].read_text(encoding="utf-8") and "error" in bad


def test_on_reject_holds_proposal(ctx):
    # given a proposal / when the calendar write is rejected
    pid = propose(ctx)
    _on_reject(ctx, "add_calendar_event", {"proposal_id": pid}, "다음 주에")
    _on_reject(ctx, "remove_calendar_event", {"event_id": "E-9"}, "x")  # unknown event is ignored
    # then
    assert ctx.state.proposal(pid)["status"] == "held"


def test_parse_local_datetime_defaults_to_kst():
    # given / when / then
    assert parse_local_datetime("2026-12-20T14:00").utcoffset().total_seconds() == 9 * 3600
    assert parse_local_datetime("2026-12-20T14:00+00:00").utcoffset().total_seconds() == 0


def test_langsmith_meta_reads_environment():
    # given LangSmith variables / when / then
    on = langsmith_meta({"LANGSMITH_TRACING": "true", "LANGSMITH_API_KEY": "k", "LANGSMITH_PROJECT": "codi-demo"})
    assert on == {"langsmith_tracing": True, "langsmith_project": "codi-demo"}
    assert langsmith_meta({"LANGSMITH_TRACING": "true"})["langsmith_tracing"] is False


# --- fake model -----------------------------------------------------------------------

CAL = {"owner_busy": [{"start": "2026-12-16T18:00", "end": "2026-12-16T21:00"}],
       "codi_sessions": [{"event_id": "E-1", "start": "2026-12-17T19:00", "end": "2026-12-17T20:00"}],
       "session_slots": [{"start": f"2026-12-{d}T19:00", "end": f"2026-12-{d}T20:00"} for d in (15, 16, 17, 19, 20, 21)]}


@pytest.mark.parametrize("not_before,exam,no_days,ignore,expected", [
    ("2026-12-15", "2026-12-28", [], "", "2026-12-15T19:00"),      # earliest free
    ("2026-12-16", "2026-12-28", [], "", "2026-12-19T19:00"),      # skips busy and booked
    ("2026-12-16", "2026-12-28", ["토"], "", "2026-12-20T19:00"),  # no Saturday
    ("2026-12-16", "2026-12-28", ["토", "일"], "E-1", "2026-12-17T19:00"),  # own old slot ignored
    ("2026-12-16", "2026-12-17", [], "", None),                   # nothing before the exam
])
def test_pick_slot(not_before, exam, no_days, ignore, expected):
    # given a calendar / when picking / then
    slot = pick_slot(CAL, not_before, exam, no_days, ignore)
    assert (slot["start"] if slot else None) == expected


def test_analyse_separates_slips_new_gaps_and_repeats(workspace):
    # given sheet B (repeat on a reviewed concept + a slip) and sheet A (new gap + slip on resolved concept)
    sheet_b, _ = workspace.sheet("data/sheets/B_2026-12-14_math.json")
    sheet_a, _ = workspace.sheet(SHEET_A)
    # when
    gaps_b, slips_b = analyse(sheet_b, workspace.learning_history("학생B"), ["예시", "그림", "단계별"])
    gaps_a, slips_a = analyse(sheet_a, workspace.learning_history("학생A"), ["예시", "단계별", "그림"])
    # then a reviewed concept wrong again gets the next untried style, a new gap the first preference
    assert gaps_b[0]["repeated"] is True and gaps_b[0]["style"] == "그림" and "예시" in gaps_b[0]["why_style"]
    assert slips_b[0]["concept"] == "연립방정식 활용"
    assert gaps_a[0]["concept"] == "관계대명사 what" and gaps_a[0]["style"] == "예시" and not gaps_a[0]["repeated"]
    assert slips_a[0]["resolved"] is True


def test_next_step_starts_by_reading_the_sheet():
    # given only the event prompt / when
    msg = next_step([HumanMessage(f'<event>{{"type": "graded_sheet_arrived", "file": "{SHEET_A}"}}</event>'
                                  '<profile>{"preferences": {}, "user": {"goal": ""}}</profile>지금 시각: 2026-12-14T17:00')])
    # then
    assert msg.tool_calls[0]["name"] == "read_graded_sheet" and msg.tool_calls[0]["args"] == {"file": SHEET_A}


def test_next_step_writer_mode_reads_problem_bank():
    # given a worksheet-writer brief / when
    brief = {"student": "학생A", "max_problems": 2, "concepts": [{"concept": "수동태", "style": "그림", "why_style": "w"}]}
    msg = next_step([HumanMessage(WRITER_MARK + " " + json.dumps(brief, ensure_ascii=False))])
    # then
    assert msg.tool_calls[0]["name"] == "get_problem_bank"


def test_next_step_writer_respects_max_problems(workspace):
    # given a brief limited to 2 problems and the bank answer
    brief = {"student": "학생A", "max_problems": 2, "concepts": [{"concept": "수동태", "style": "그림", "why_style": "w"}]}
    first = next_step([HumanMessage(WRITER_MARK + " " + json.dumps(brief, ensure_ascii=False))])
    bank = ToolMessage(json.dumps(workspace.problems("수동태"), ensure_ascii=False), tool_call_id=first.tool_calls[0]["id"])
    # when
    done = next_step([HumanMessage(WRITER_MARK + " " + json.dumps(brief, ensure_ascii=False)), first, bank])
    # then
    assert not done.tool_calls and "2. [수동태]" in done.content and "3. [수동태]" not in done.content
    assert "(그림)" in done.content


def test_next_step_unknown_event_is_silent():
    # given / when
    msg = next_step([HumanMessage('<event>{"type": "weather"}</event>')])
    # then
    assert not msg.tool_calls and msg.content.startswith("개입 없음")


def test_fake_model_binds_tools_and_generates():
    # given / when
    model = ScriptedDemoChatModel().bind_tools([])
    out = model.invoke([HumanMessage('<event>{"type": "scheduled_check", "at": "2026-12-14T21:00"}</event>')])
    # then
    assert isinstance(out, AIMessage) and out.tool_calls[0]["name"] == "get_previous_state"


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
