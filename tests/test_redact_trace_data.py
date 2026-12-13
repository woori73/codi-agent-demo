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
    # given a trace with a decision, a tool call, an approval and a rejection
    tr = RunTrace("approve 1/한글", {"date": "2026-12-18"}, clock=_clock())
    tr.record_decision("학생A", True, "시험 대비 수업")
    tr.record_tool_call("add_calendar_event", {"title": "t"}, {"saved": True})
    tr.record_approval("add_calendar_event", {"title": "t"}, True, "")
    tr.record_approval("prepare_message", {"to_label": "x"}, False, "상담 후 결정")
    tr.set_messages([HumanMessage("hi"), AIMessage("판단 완료")])
    tr.final_report = "보고"
    # when
    path = tr.write(tmp_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    # then
    assert path.name == "20261218-090001_approve-1.json"
    assert data["summary"]["decisions"][0]["student"] == "학생A"
    assert data["summary"]["actions_done"][0]["tool"] == "add_calendar_event"
    assert data["summary"]["actions_held"][0]["보류 사유"] == "상담 후 결정"
    assert data["summary"]["message_sent"] is False
    assert [e["seq"] for e in data["events"]] == [1, 2, 3, 4]
    assert data["final_report"] == "보고" and data["messages"][1]["text"] == "판단 완료"


def test_trace_summary_marks_failed_write_as_held():
    # given a failed write / when / then
    tr = RunTrace("x", {}, clock=_clock())
    tr.record_tool_call("prepare_message", {"to_label": "x"}, {"error": "boom"}, ok=False)
    assert tr.summary()["actions_held"][0]["status"].startswith("failed")


def test_serialize_message_handles_blocks_and_tool_calls():
    # given an AI message with thinking + text blocks and a tool call
    ai = AIMessage(content=[{"type": "thinking", "thinking": "생각"}, {"type": "text", "text": "확인"}],
                   tool_calls=[{"name": "check_absences", "args": {"date": "d"}, "id": "1"}])
    tool = ToolMessage(content="{}", tool_call_id="1", name="check_absences")
    # when
    out_ai, out_tool = serialize_message(ai), serialize_message(tool)
    # then
    assert out_ai["text"] == "확인" and out_ai["thinking_summary"] == "생각"
    assert out_ai["tool_calls"] == [{"name": "check_absences", "args": {"date": "d"}}]
    assert out_tool["role"] == "tool" and out_tool["name"] == "check_absences"
    assert message_text(None) == ""


# --- data -----------------------------------------------------------------------------

def test_absences_lists_only_absent_students_without_phone_numbers(dataset):
    # given / when
    out = dataset.absences("2026-12-18")
    # then
    assert [a["student"] for a in out["absent"]] == ["학생B", "학생E"]
    assert out["present_count"] == 2
    assert "010" not in json.dumps(out, ensure_ascii=False)


def test_absences_unknown_date(dataset):
    # given / when / then
    assert dataset.absences("2030-01-01")["found"] is False


def test_parent_phone_lookup(dataset):
    # given / when / then
    assert dataset.parent_phone("학생A 학부모") == "010-0000-0001"
    with pytest.raises(KeyError):
        dataset.parent_phone("누구")


def test_sample_data_contains_only_fake_numbers(dataset):
    # given all students / when / then every number is a 010-0000-XXXX placeholder
    from codi_demo.phone import require_fake_number
    for s in dataset.raw["students"]:
        require_fake_number(s["parent_phone"])
