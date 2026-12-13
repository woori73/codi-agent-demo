"""End-to-end event replays through the real Deep Agent graph (scripted fake model + fake phone)."""

import json
from pathlib import Path

from codi_demo.agent import build_agent, load_events, replay
from codi_demo.approval import ApprovalDecision, AutoApprover, AutoRejecter
from codi_demo.cli import load_dotenv, main
from codi_demo.data import Workspace
from codi_demo.fake_model import ScriptedDemoChatModel
from codi_demo.phone import FakePhoneDriver, FlakyScreenDriver
from codi_demo.state import StateStore
from codi_demo.tools import DemoContext
from codi_demo.trace import RunTrace

EVENTS = Path(__file__).resolve().parents[1] / "data" / "events"


class RecordingApprover:
    def __init__(self, decisions):
        self.decisions, self.seen = list(decisions), []

    def decide(self, tool, args, description=""):
        self.seen.append(tool)
        return self.decisions.pop(0) if self.decisions else ApprovalDecision(True)


def replay_case(workspace, case, approver, tmp_path, phone=None):
    phone = phone or FakePhoneDriver()
    ctx = DemoContext(workspace, phone, RunTrace(case, {}), StateStore(), tmp_path / "out")
    agent = build_agent(ScriptedDemoChatModel(), ctx)
    outcomes = replay(agent, ctx, load_events(str(EVENTS / f"{case}.jsonl")), approver)
    return ctx, outcomes


def outcomes_of(ctx):
    return [t["outcome"] for t in ctx.trace.summary()["triggers"]]


def plan_text(ctx):
    return next(ctx.out_dir.glob("*_plan.md")).read_text(encoding="utf-8")


def test_normal_concept_gap_gets_plan_and_session_after_approval(workspace, tmp_path):
    # given a new graded sheet with a concept gap, then the 21:00 check
    approver = RecordingApprover([])
    # when
    ctx, outcomes = replay_case(workspace, "1_normal", approver, tmp_path)
    # then approval was asked before the calendar write; no parent message for a first-time gap
    assert approver.seen == ["add_calendar_event"]
    assert len(ctx.phone.calendar) == 1 and ctx.phone.drafts == [] and ctx.phone.sent == []
    kinds = [e["type"] + ":" + e.get("tool", "") for e in ctx.trace.events]
    assert kinds.index("approval:add_calendar_event") < kinds.index("tool_call:add_calendar_event")
    plan = plan_text(ctx)
    assert "관계대명사 what" in plan and "**예시**" in plan and "## 근거" in plan
    assert "현재완료 vs 과거시제 [2]번 — 단순 실수" in plan
    # and the built-in planning and the subagent are visible in the trace
    assert any(e["type"] == "plan" for e in ctx.trace.events)
    sub = next(e for e in ctx.trace.events if e["type"] == "subagent")
    assert sub["subagent"] == "worksheet-writer" and "### 문제" in sub["result"]
    assert outcomes_of(ctx) == ["acted", "silent"]


def test_same_concept_wrong_again_changes_method_and_prepares_parent_message(workspace, tmp_path):
    # given a sheet where a concept reviewed with '예시' is wrong again
    approver = RecordingApprover([])
    # when
    ctx, outcomes = replay_case(workspace, "2_method_change", approver, tmp_path)
    # then the method changed (not just difficulty) and the repeated issue triggers a parent draft
    plan = plan_text(ctx)
    assert "**그림**" in plan and "'예시' 방식으로 복습" in plan
    assert approver.seen == ["add_calendar_event", "prepare_message"]
    assert len(ctx.phone.drafts) == 1 and ctx.phone.sent == []
    assert "보내기는 누르지 않음" in outcomes[0].final_report


def test_duplicate_sheet_is_silent(workspace, tmp_path):
    # given the same sheet file arriving twice
    approver = RecordingApprover([])
    # when
    ctx, outcomes = replay_case(workspace, "3_duplicate", approver, tmp_path)
    # then the second event does nothing and says there is no new information
    assert outcomes_of(ctx) == ["acted", "silent"]
    assert approver.seen == ["add_calendar_event"] and len(ctx.phone.calendar) == 1
    assert "새 정보 없음" in outcomes[1].final_report
    assert len(list(ctx.out_dir.glob("*.md"))) == 1


def test_regrade_correction_withdraws_and_removes_event(workspace, tmp_path):
    # given a proposal whose only evidence is later regraded as correct
    approver = RecordingApprover([])
    # when
    ctx, outcomes = replay_case(workspace, "4_regrade_withdraw", approver, tmp_path)
    # then the proposal is withdrawn and the calendar removal went through approval
    assert approver.seen == ["add_calendar_event", "remove_calendar_event"]
    assert ctx.phone.calendar == [] and ctx.state.proposal("P-1")["status"] == "withdrawn"
    assert list(ctx.out_dir.glob("*_withdrawal.md"))
    assert "철회" in outcomes[1].final_report


def test_rejection_records_hold_reason_and_is_not_reproposed(workspace, tmp_path):
    # given a teacher who rejects the session
    reason = "다음 주 수업 시간에 직접 다룰 예정"
    # when
    ctx, outcomes = replay_case(workspace, "5_reject_hold", AutoRejecter(reason), tmp_path)
    # then nothing was written to the phone, the hold reason is logged, and 21:00 stays silent
    assert ctx.phone.calendar == [] and ctx.phone.drafts == []
    held = ctx.trace.summary()["triggers"][0]["actions_held"]
    assert held[0]["보류 사유"] == reason
    assert ctx.state.proposal("P-1")["status"] == "held" and ctx.state.proposal("P-1")["hold_reason"] == reason
    assert outcomes_of(ctx) == ["acted", "silent"]
    assert reason in outcomes[0].final_report and "다시 제안하지 않음" in outcomes[1].final_report
    assert len([e for e in ctx.trace.events if e["type"] == "approval"]) == 1


def test_message_rejection_keeps_calendar_event(workspace, tmp_path):
    # given approve calendar, reject the parent message
    approver = RecordingApprover([ApprovalDecision(True), ApprovalDecision(False, "문구 수정 필요")])
    # when
    ctx, outcomes = replay_case(workspace, "2_method_change", approver, tmp_path)
    # then
    assert len(ctx.phone.calendar) == 1 and ctx.phone.drafts == []
    assert "문구 수정 필요" in outcomes[0].final_report


def test_preference_change_changes_behaviour(workspace, tmp_path):
    # given the same events with the base profile and with the changed profile
    alt = Workspace.load(workspace.data_dir, workspace.data_dir / "profile_alt.json")
    # when
    base_ctx, _ = replay_case(workspace, "1_normal", AutoApprover(), tmp_path / "base")
    alt_ctx, _ = replay_case(alt, "1_normal", AutoApprover(), tmp_path / "alt")
    # then style, day, problem count and parent contact follow the preference
    base_plan, alt_plan = plan_text(base_ctx), plan_text(alt_ctx)
    assert "**예시**" in base_plan and "**그림**" in alt_plan
    assert base_ctx.phone.calendar[0]["begin"].weekday() == 5  # Saturday allowed in the base profile
    assert alt_ctx.phone.calendar[0]["begin"].weekday() not in (5, 6)
    assert base_ctx.phone.drafts == [] and len(alt_ctx.phone.drafts) == 1
    assert "5. [" in alt_plan and "6. [" not in alt_plan and "6. [" in base_plan


def test_exam_moved_earlier_reslots_session(workspace, tmp_path):
    # given a booked session, then the exam is moved before it
    approver = RecordingApprover([])
    # when
    ctx, outcomes = replay_case(workspace, "7_exam_date_changed", approver, tmp_path)
    # then a new earlier slot is added and the old one removed, both with approval
    assert approver.seen == ["add_calendar_event", "add_calendar_event", "remove_calendar_event"]
    assert [ev["begin"].strftime("%m-%d %H:%M") for ev in ctx.phone.calendar] == ["12-15 19:00"]
    assert any(d["action"] == "reslot" for d in ctx.trace.summary()["triggers"][1]["decisions"])


def test_slip_on_resolved_concept_is_silent(workspace, tmp_path):
    # given a sheet with only a careless slip on an already-resolved concept
    approver = RecordingApprover([])
    # when
    ctx, outcomes = replay_case(workspace, "8_resolved_silent", approver, tmp_path)
    # then nothing is proposed or written
    assert approver.seen == [] and ctx.phone.calendar == [] and not ctx.out_dir.exists()
    assert outcomes_of(ctx) == ["silent", "silent"]
    assert outcomes[0].final_report.startswith("개입 없음")


def test_screen_read_retry_after_empty_read(workspace, tmp_path):
    # given a phone whose first screen read is empty
    phone = FlakyScreenDriver(FakePhoneDriver(), empty_reads=1)
    # when
    ctx, _ = replay_case(workspace, "1_normal", AutoApprover(), tmp_path, phone=phone)
    # then the agent read twice in a row and continued
    reads = [e for e in ctx.trace.events if e["type"] == "tool_call" and e["tool"] == "read_phone_screen"]
    assert reads[0]["result"]["empty"] is True and reads[1]["result"]["empty"] is False
    assert len(phone.inner.calendar) == 1


def test_cli_watch_fake_run_works_with_demo_account_from_env(tmp_path, monkeypatch):
    # given a .env-style demo calendar account meant for the real phone (bug: fake saves failed)
    monkeypatch.setenv("CODI_DEMO_CALENDAR_ACCOUNT", "another.demo@example.com")
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    # when
    code = main(["watch", "--events", str(EVENTS / "1_normal.jsonl"), "--fake-model", "--fake-phone",
                 "--auto-approve", "--case", "cli", "--runs-dir", str(tmp_path),
                 "--state", str(tmp_path / "state.json"), "--out-dir", str(tmp_path / "out")])
    # then the calendar save succeeded and the log is complete
    assert code == 0
    log = json.loads(next(tmp_path.glob("*_cli.json")).read_text(encoding="utf-8"))
    assert log["meta"]["model"].startswith("scripted-fake")
    assert log["summary"]["message_sent"] is False
    done = log["summary"]["triggers"][0]["actions_done"]
    assert done[0]["tool"] == "add_calendar_event" and done[0]["status"] == "executed"
    assert log["input"]["events"][0]["type"] == "graded_sheet_arrived"


def test_cli_keep_state_carries_over_between_runs(tmp_path):
    # given a first replay of a sheet
    args = ["watch", "--events", str(EVENTS / "1_normal.jsonl"), "--fake-model", "--fake-phone", "--auto-approve",
            "--runs-dir", str(tmp_path), "--state", str(tmp_path / "s.json"), "--out-dir", str(tmp_path / "o")]
    main(args + ["--case", "first"])
    # when the same sheet is replayed again with the kept state
    main(args + ["--case", "second", "--keep-state"])
    # then the second run is silent
    log = json.loads(next(tmp_path.glob("*_second.json")).read_text(encoding="utf-8"))
    assert [t["outcome"] for t in log["summary"]["triggers"]] == ["silent", "silent"]


def test_load_dotenv_sets_only_missing_values(tmp_path):
    # given a .env file and an existing variable
    env_file = tmp_path / ".env"
    env_file.write_text("# c\nA=1\nexport B='2'\nC=\nD=keep\n", encoding="utf-8")
    environ = {"D": "orig"}
    # when
    n = load_dotenv(env_file, environ)
    # then
    assert n == 2 and environ == {"A": "1", "B": "2", "D": "orig"}
