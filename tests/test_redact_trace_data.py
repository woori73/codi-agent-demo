import json
from datetime import datetime, timedelta

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from codi_demo.data import KST
from codi_demo.redact import ScreenRedactor, mask_numbers
from codi_demo.trace import RunTrace, message_text, serialize_message


# --- redaction ------------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("연락처 012-3456-7890", "연락처 [전화번호 가림]"),
    ("02-000-0000 사무실", "[전화번호 가림] 사무실"),
    ("+82 12 0000 0000", "[전화번호 가림]"),
    ("주문번호 12345678", "주문번호 [숫자 가림]"),
    ("2026-12-20 14:00 - 15:30", "2026-12-20 14:00 - 15:30"),
])
def test_mask_numbers(raw, expected):
    # given text with/without phone-like digits / when / then
    assert mask_numbers(raw) == expected


def test_redactor_drops_text_not_produced_by_our_actions():
    # given a screen with our event, a UI label and someone else's private content
    r = ScreenRedactor()
    r.add_own("보강: 학생A (고2 영어 내신반)")
    screen = ["캘린더", "보강: 학생A (고2 영어 내신반)", "엄마 생신 저녁", "김OO님의 새 메시지"]
    # when
    kept, dropped = r.redact(screen)
    # then only the label and our own text survive
    assert kept == ["캘린더", "보강: 학생A (고2 영어 내신반)"]
    assert dropped == 2


def test_redactor_keeps_truncated_own_text_but_masks_numbers():
    # given our message body containing a fake number, shown truncated by the app
    r = ScreenRedactor()
    r.add_own("안내: 회신은 010-0000-0001 로 부탁드립니다")
    # when
    kept, dropped = r.redact(["안내: 회신은 010-0000-0001", "010-0000-0001"])
    # then both are kept (substrings of our text) but digits are masked
    assert kept == ["안내: 회신은 [전화번호 가림]", "[전화번호 가림]"]
    assert dropped == 0


def test_redactor_drops_everything_when_nothing_is_ours():
    # given no own texts / when / then
    assert ScreenRedactor().redact(["개인 메모", "", "  "]) == ([], 1)


# --- trace ----------------------------------------------------------------------------

def _clock():
    t = [datetime(2026, 12, 18, 9, 0, 0, tzinfo=KST)]

    def tick():
        t[0] += timedelta(seconds=1)
        return t[0]
    return tick


def test_trace_writes_file_with_all_sections(tmp_path):
    # given a trace with one trigger: a decision, a tool call, an approval and a rejection
    tr = RunTrace("approve 1/한글", {"events_file": "x.jsonl"}, clock=_clock())
    tr.begin_trigger({"type": "graded_sheet_arrived", "file": "f"})
    tr.record_decision("학생A", "propose", "개념 빈틈", ["f 4번"], "P-1")
    tr.record_tool_call("add_calendar_event", {"title": "t"}, {"saved": True})
    tr.record_approval("add_calendar_event", {"title": "t"}, True, "")
    tr.record_approval("prepare_message", {"to_label": "x"}, False, "상담 후 결정")
    tr.end_trigger("보고")
    tr.set_messages([HumanMessage("hi"), AIMessage("판단 완료")])
    tr.final_report = "보고"
    # when
    path = tr.write(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    # then
    assert path.name == "20261218-090001_approve-1.json"
    trig = data["summary"]["triggers"][0]
    assert trig["event"]["type"] == "graded_sheet_arrived" and trig["outcome"] == "acted"
    assert trig["decisions"][0] == {"student": "학생A", "action": "propose", "reason": "개념 빈틈", "proposal_id": "P-1"}
    assert trig["actions_done"][0]["tool"] == "add_calendar_event"
    assert trig["actions_held"][0]["보류 사유"] == "상담 후 결정"
    assert data["summary"]["message_sent"] is False
    assert all(e.get("trigger") == 1 for e in data["events"])
    assert data["final_report"] == "보고" and data["messages"][0]["messages"][1]["text"] == "판단 완료"


def test_trace_trigger_without_actions_is_silent():
    # given a trigger where only reads and a no_action decision happened
    tr = RunTrace("x", {}, clock=_clock())
    tr.begin_trigger({"type": "scheduled_check"})
    tr.record_tool_call("get_previous_state", {}, {"proposals": []})
    tr.record_decision("전체", "no_action", "새 정보 없음")
    # when
    tr.end_trigger("개입 없음")
    # then
    assert tr.summary()["triggers"][0]["outcome"] == "silent"


def test_trace_records_plan_and_subagent_events():
    # given / when
    tr = RunTrace("x", {}, clock=_clock())
    tr.begin_trigger({"type": "graded_sheet_arrived"})
    tr.record_plan([{"content": "a", "status": "pending"}])
    tr.record_subagent("worksheet-writer", "brief", "worksheet")
    # then
    kinds = [e["type"] for e in tr.events]
    assert kinds == ["trigger", "plan", "subagent"]


def test_trace_summary_marks_failed_write_as_held():
    # given a failed write and a calendar save that stopped / when / then
    tr = RunTrace("x", {}, clock=_clock())
    tr.record_tool_call("prepare_message", {"to_label": "x"}, {"error": "boom"}, ok=False)
    tr.record_tool_call("add_calendar_event", {}, {"saved": False, "stopped": True})
    held = tr.summary()["triggers"][0]["actions_held"]
    assert held[0]["status"].startswith("not done") and len(held) == 2


def test_serialize_message_handles_blocks_and_tool_calls():
    # given an AI message with thinking + text blocks and a tool call
    ai = AIMessage(content=[{"type": "thinking", "thinking": "생각"}, {"type": "text", "text": "확인"}],
                   tool_calls=[{"name": "read_graded_sheet", "args": {"file": "f"}, "id": "1"}])
    tool = ToolMessage(content="{}", tool_call_id="1", name="read_graded_sheet")
    # when
    out_ai, out_tool = serialize_message(ai), serialize_message(tool)
    # then
    assert out_ai["text"] == "확인" and out_ai["thinking_summary"] == "생각"
    assert out_ai["tool_calls"] == [{"name": "read_graded_sheet", "args": {"file": "f"}}]
    assert out_tool["role"] == "tool" and out_tool["name"] == "read_graded_sheet"
    assert message_text(None) == ""


# --- data -----------------------------------------------------------------------------

def test_learning_history_has_labels_but_no_phone_numbers(workspace):
    # given / when
    out = workspace.learning_history("학생B")
    # then
    assert out["parent_label"] == "학생B 학부모"
    assert out["concepts"]["일차함수 기울기"]["tried_styles"][0]["style"] == "예시"
    assert "010" not in json.dumps(out, ensure_ascii=False)


def test_parent_phone_lookup(workspace):
    # given / when / then
    assert workspace.parent_phone("학생A 학부모") == "010-0000-0001"
    with pytest.raises(KeyError):
        workspace.parent_phone("누구")


def test_sample_data_contains_only_fake_numbers(workspace):
    # given all students / when / then every number is a 010-0000-XXXX placeholder
    from codi_demo.phone import require_fake_number
    for s in workspace.students["students"]:
        require_fake_number(s["parent_phone"])


def test_sheet_hash_is_stable_and_differs_between_files(workspace):
    # given / when
    _, h1 = workspace.sheet("data/sheets/A_2026-12-14_english.json")
    _, h2 = workspace.sheet("data/sheets/A_2026-12-14_english.json")
    _, h3 = workspace.sheet("data/sheets/B_2026-12-14_math.json")
    # then
    assert h1 == h2 and h1 != h3


def test_sheet_outside_data_dir_is_refused(workspace):
    # given a path outside data/ / when / then
    with pytest.raises(FileNotFoundError):
        workspace.sheet("README.md")


def test_problem_bank_unknown_concept(workspace):
    # given / when / then
    assert workspace.problems("없는 개념")["found"] is False


def test_alt_profile_differs_only_in_preferences(workspace):
    # given the base profile and the preference-changed one
    from codi_demo.data import Workspace
    alt = Workspace.load(workspace.data_dir, workspace.data_dir / "profile_alt.json")
    # when / then
    assert alt.profile["user"] == workspace.profile["user"]
    assert alt.profile["preferences"]["student_styles"]["학생A"][0] == "그림"
    assert workspace.profile["preferences"]["student_styles"]["학생A"][0] == "예시"


# --- state store ----------------------------------------------------------------------

def test_state_store_persists_and_reloads(tmp_path):
    # given a store with a proposal and a calendar event
    from codi_demo.state import StateStore
    st = StateStore(tmp_path / "s.json")
    p = st.add_proposal(student="학생A", subject="영어", sheet_file="f", concepts=["c"], problem_ids=[4])
    st.add_calendar_event(p["id"], "복습", "2026-12-19T10:00", "2026-12-19T11:00")
    st.mark_processed("abc", "f", "학생A", "2026-12-14T17:00")
    # when
    again = StateStore(tmp_path / "s.json")
    # then
    assert again.proposal("P-1")["status"] == "scheduled"
    assert again.is_processed("abc")
    assert again.scheduled_sessions()[0]["event_id"] == "E-1"
    assert again.view("학생B")["proposals"] == []


def test_state_store_hold_marks_proposal_held(tmp_path):
    # given / when
    from codi_demo.state import StateStore
    st = StateStore()
    p = st.add_proposal(student="학생D", subject="영어", sheet_file="f", concepts=[], problem_ids=[])
    st.hold(p["id"], "add_calendar_event", "다음 주에 직접")
    # then
    assert st.proposal("P-1")["status"] == "held" and st.proposal("P-1")["hold_reason"] == "다음 주에 직접"
