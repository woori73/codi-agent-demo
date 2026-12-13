"""End-to-end flow through the real Deep Agent graph with the scripted fake model + fake phone."""

import json

from codi_demo.agent import build_agent, run_agent
from codi_demo.approval import ApprovalDecision, AutoApprover, AutoRejecter
from codi_demo.cli import load_dotenv, main
from codi_demo.fake_model import ScriptedDemoChatModel
from codi_demo.phone import FakePhoneDriver, FlakyScreenDriver
from codi_demo.tools import DemoContext
from codi_demo.trace import RunTrace


def run(dataset, date, approver, phone=None):
    phone = phone or FakePhoneDriver()
    trace = RunTrace(date, {"date": date})
    agent = build_agent(ScriptedDemoChatModel(), DemoContext(dataset, phone, trace))
    outcome = run_agent(agent, date, approver, trace)
    return outcome, trace, phone


class RecordingApprover:
    def __init__(self, decisions):
        self.decisions, self.seen = list(decisions), []

    def decide(self, tool, args, description=""):
        self.seen.append(tool)
        return self.decisions.pop(0)


def test_approval_flow_adds_event_and_prepares_message(dataset):
    # given an owner who approves
    approver = RecordingApprover([ApprovalDecision(True), ApprovalDecision(True)])
    # when
    outcome, trace, phone = run(dataset, "2026-12-15", approver)
    # then approval was asked before each phone write, and nothing was sent
    assert approver.seen == ["add_calendar_event", "prepare_message"]
    assert len(phone.calendar) == 1 and len(phone.drafts) == 1 and phone.sent == []
    kinds = [e["type"] + ":" + e.get("tool", "") for e in trace.events]
    assert kinds.index("approval:add_calendar_event") < kinds.index("tool_call:add_calendar_event")
    assert kinds.index("approval:prepare_message") < kinds.index("tool_call:prepare_message")
    assert "보내기는 누르지 않음" in outcome.final_report


def test_rejection_path_records_reason_and_skips_message(dataset):
    # given an owner who rejects the calendar event
    outcome, trace, phone = run(dataset, "2026-12-17", AutoRejecter("학부모와 통화 후 일정 확정 예정"))
    # then no phone write happened and the hold reason is in the log and the report
    assert phone.calendar == [] and phone.drafts == []
    held = trace.summary()["actions_held"]
    assert held[0]["보류 사유"] == "학부모와 통화 후 일정 확정 예정"
    assert "학부모와 통화 후 일정 확정 예정" in outcome.final_report


def test_message_rejection_keeps_calendar_event(dataset):
    # given approve calendar, reject message
    approver = RecordingApprover([ApprovalDecision(True), ApprovalDecision(False, "문구 수정 필요")])
    # when
    outcome, trace, phone = run(dataset, "2026-12-15", approver)
    # then
    assert len(phone.calendar) == 1 and phone.drafts == []
    assert "문구 수정 필요" in outcome.final_report


def test_no_makeup_needed_means_no_phone_action_and_no_approval(dataset):
    # given a date where every absence is already covered
    approver = RecordingApprover([])
    # when
    outcome, trace, phone = run(dataset, "2026-12-19", approver)
    # then
    assert approver.seen == [] and phone.calendar == [] and phone.drafts == []
    assert [d["makeup_needed"] for d in trace.summary()["decisions"]] == [False, False]
    assert "보강 불필요" in outcome.final_report


def test_screen_read_retry_after_empty_read(dataset):
    # given a phone whose first screen read is empty
    phone = FlakyScreenDriver(FakePhoneDriver(), empty_reads=1)
    # when
    outcome, trace, _ = run(dataset, "2026-12-18", AutoApprover(), phone=phone)
    # then the agent read twice in a row and continued
    reads = [e for e in trace.events if e["type"] == "tool_call" and e["tool"] == "read_phone_screen"]
    assert reads[0]["result"]["empty"] is True and reads[1]["result"]["empty"] is False
    assert len(phone.inner.drafts) == 1


def test_cli_fake_run_writes_log(tmp_path, monkeypatch):
    # given the CLI in fake mode
    monkeypatch.delenv("CODI_DEMO_CALENDAR_ACCOUNT", raising=False)
    # when
    code = main(["run", "--date", "2026-12-16", "--fake-model", "--fake-phone", "--auto-approve",
                 "--case", "cli", "--runs-dir", str(tmp_path)])
    # then
    assert code == 0
    log = json.loads(next(tmp_path.glob("*_cli.json")).read_text(encoding="utf-8"))
    assert log["meta"]["model"].startswith("scripted-fake")
    assert log["summary"]["message_sent"] is False
    assert [d["makeup_needed"] for d in log["summary"]["decisions"]] == [True, False]


def test_load_dotenv_sets_only_missing_values(tmp_path):
    # given a .env file and an existing variable
    env_file = tmp_path / ".env"
    env_file.write_text("# c\nA=1\nexport B='2'\nC=\nD=keep\n", encoding="utf-8")
    environ = {"D": "orig"}
    # when
    n = load_dotenv(env_file, environ)
    # then
    assert n == 2 and environ == {"A": "1", "B": "2", "D": "orig"}
