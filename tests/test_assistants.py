"""Asking several AI assistants: arrival order, 60 s status, 3-minute cap, synthesis timing,
approval before dispatch, decision stats, learned how-to memory, config merge."""

import json
from pathlib import Path

import pytest
from conftest import FakeAdb

from codi_demo.agent import build_agent, load_events, replay
from codi_demo.approval import ApprovalDecision, AutoApprover, AutoRejecter, InteractiveApprover
from codi_demo.assistants import (
    AssistantDispatchError,
    AssistantSpec,
    HowtoMemory,
    VirtualClock,
    adoption,
    build_runtime,
    load_config,
    merge_config,
    run_panel,
)
from codi_demo.assistants.backends import ScriptedAssistant
from codi_demo.assistants.base import local_config_path
from codi_demo.assistants.fake_phone import FakeApp, FakeAssistantPhone
from codi_demo.assistants.panel import annotate_langsmith, ask_panel
from codi_demo.assistants.phone_app import (
    AdbAssistantPhone,
    PhoneAppBackend,
    adb_input_text,
    find_reply,
    find_send,
    send_intent_command,
)
from codi_demo.assistants.synth import RuleSynthesizer, stance_of
from codi_demo.cli import main
from codi_demo.phone import AdbPhoneDriver, FakePhoneDriver, UiNode
from codi_demo.state import StateStore
from codi_demo.tools import DemoContext, prepare_question
from codi_demo.trace import RunTrace

ROOT = Path(__file__).resolve().parents[1]
EVENT9 = ROOT / "data" / "events" / "9_ask_assistants.jsonl"
PKG = "com.example.aiapp"
QUESTION = "이 학생 복습은 A안과 B안 중 어느 쪽이 나을까요? 짧게 답해 주세요."


def spec(aid, backend="fake", **kw):
    return AssistantSpec(id=aid, label=aid.upper(), backend=backend, **kw)


def scripted(clock, aid, delay, answer=None):
    return ScriptedAssistant(spec(aid), clock, answer or f"{aid}: B안을 권합니다. 이유는 이렇습니다.", delay)


def phone_setup(clock=None, **app_kw):
    clock = clock or VirtualClock()
    app = FakeApp(PKG, "B안을 권합니다. 그림으로 다시 설명하고 짧은 퀴즈로 확인하세요.", delay_s=10, **app_kw)
    phone = FakeAssistantPhone(clock, {PKG: app})
    return clock, app, phone


def phone_backend(clock, phone, memory, aid="ai_app"):
    return PhoneAppBackend(spec(aid, "phone_app", package=PKG, launch={"method": "send_intent"}), phone, memory, clock)


def wait_reply(backend, clock, limit=200):
    while clock.now() < limit:
        r = backend.poll()
        if r is not None:
            return r
        clock.sleep(3)
    return None


# --- config ----------------------------------------------------------------------------

def test_local_config_overrides_and_extends_defaults(tmp_path):
    # given a default list and a git-ignored local file that changes one app and adds a new one
    base = {"assistants": [{"id": "a", "label": "A", "backend": "fake"},
                           {"id": "b", "label": "B", "backend": "phone_app", "package": "com.example.b"}],
            "fake": {"a": {"delay_s": 5, "answer": "x"}}}
    local = {"assistants": [{"id": "b", "enabled": False},
                            {"id": "new_app", "name": "새 비서", "backend": "phone_app", "package": "com.example.new",
                             "launch": {"method": "send_intent"}, "category": "공공 AI"}],
             "fake": {"a": {"delay_s": 9}}}
    (tmp_path / "assistants.json").write_text(json.dumps(base), encoding="utf-8")
    (tmp_path / "assistants.local.json").write_text(json.dumps(local, ensure_ascii=False), encoding="utf-8")
    # when
    cfg = load_config(tmp_path / "assistants.json")
    # then b is overridden (label kept), the new app is added with its display name, fake merged per key
    assert [a.id for a in cfg.assistants] == ["a", "b", "new_app"]
    assert cfg.by_id("b").enabled is False and cfg.by_id("b").label == "B"
    assert cfg.by_id("new_app").label == "새 비서" and cfg.by_id("new_app").category == "공공 AI"
    assert [a.id for a in cfg.enabled()] == ["a", "new_app"]
    assert cfg.fake["a"] == {"delay_s": 9, "answer": "x"}
    assert cfg.sources == ["assistants.json", "assistants.local.json"]


def test_missing_local_config_means_defaults(tmp_path):
    # given only the default file
    base = {"assistants": [{"id": "a", "label": "A", "backend": "fake"}]}
    (tmp_path / "assistants.json").write_text(json.dumps(base), encoding="utf-8")
    # when
    cfg = load_config(tmp_path / "assistants.json")
    # then
    assert [a.id for a in cfg.assistants] == ["a"] and cfg.sources == ["assistants.json"]
    assert local_config_path(tmp_path / "assistants.json").name == "assistants.local.json"


def test_merge_config_does_not_change_the_base():
    # given / when
    base = {"assistants": [{"id": "a", "label": "A"}]}
    merged = merge_config(base, {"assistants": [{"id": "a", "label": "Z"}]})
    # then
    assert base["assistants"][0]["label"] == "A" and merged["assistants"][0]["label"] == "Z"


def test_repo_config_is_valid_and_local_file_is_git_ignored():
    # given the shipped config / when
    cfg = load_config(ROOT / "data" / "assistants.json")
    # then every enabled assistant is valid and the local overlay cannot be committed
    assert {a.id for a in cfg.enabled()} == {"claude_api", "chatgpt_app", "gemini_app", "perplexity_app"}
    assert "data/assistants.local.json" in (ROOT / ".gitignore").read_text(encoding="utf-8")


def test_config_refuses_messaging_app():
    # given a "phone_app" pointing at a messenger / when / then
    with pytest.raises(ValueError, match="messaging app"):
        AssistantSpec.from_dict({"id": "x", "backend": "phone_app", "package": "com.kakao.talk"})


# --- panel timeline ---------------------------------------------------------------------

def test_answers_are_shown_in_arrival_order_with_seconds():
    # given three assistants that answer after 30 s, 5 s and 12 s
    clock, lines = VirtualClock(), []
    backends = [scripted(clock, "slow", 30), scripted(clock, "fast", 5), scripted(clock, "mid", 12)]
    # when
    res = run_panel(backends, QUESTION, clock, lines.append, poll_interval=1)
    # then
    assert [(a["id"], a["seconds"]) for a in res.answers] == [("fast", 5), ("mid", 12), ("slow", 30)]
    assert "1. FAST — 5초" in lines and "2. MID — 12초" in lines
    assert any(line.strip() == "대기 중: SLOW, MID" for line in lines)
    assert res.status_line is None and not res.capped


def test_status_line_once_at_60_seconds_only():
    # given one assistant at 10 s and one at 90 s
    clock, lines = VirtualClock(), []
    res = run_panel([scripted(clock, "a", 10), scripted(clock, "b", 90)], QUESTION, clock, lines.append,
                    poll_interval=3)
    # when / then exactly one status line, between the two answers, and no synthesis inside the panel
    status = [line for line in lines if line.startswith("[60초]")]
    assert status == ["[60초] 1/2 도착 · 대기 중: B"]
    assert lines.index("1. A — 10초") < lines.index(status[0]) < lines.index("2. B — 90초")
    assert not any("종합" in line for line in lines)


def test_three_minute_cap_stops_waiting():
    # given an assistant that never answers
    clock, lines = VirtualClock(), []
    res = run_panel([scripted(clock, "a", 7), scripted(clock, "never", None)], QUESTION, clock, lines.append,
                    poll_interval=3)
    # when / then
    assert res.capped and res.timed_out == [{"id": "never", "label": "NEVER"}]
    assert 180 <= res.total_seconds < 185
    assert lines[-1].startswith("[180초] 시간 제한: NEVER")


class SpySynth:
    name = "spy"

    def __init__(self, clock):
        self.clock, self.calls = clock, []

    def synthesize(self, question, options, answers, context=""):
        self.calls.append((self.clock.now(), [a["id"] for a in answers]))
        return {"conclusion": "c", "common": [], "differences": [], "recommendation": "r", "evidence": [],
                "stances": {}, "recommended": "A"}


@pytest.mark.parametrize("delays,expect_ids,min_t", [((5, 40), ["a", "b"], 40), ((5, None), ["a"], 180)])
def test_synthesis_runs_once_after_all_answers_or_cap(tmp_path, delays, expect_ids, min_t):
    # given a runtime whose synthesizer records when it is called
    rt = build_runtime(fake_answers=True, fake_phone=True, emit=lambda s: None)
    rt.synthesizer = SpySynth(rt.clock)
    specs = [spec("a"), spec("b")]
    rt.config.fake.update({"a": {"delay_s": delays[0], "answer": "A안"}, "b": {"delay_s": delays[1], "answer": "B안"}})
    rt.make_backend = lambda s: ScriptedAssistant(s, rt.clock, rt.config.fake[s.id]["answer"],
                                                  rt.config.fake[s.id]["delay_s"])
    # when
    ask_panel(rt, "Q-1", QUESTION, specs, {"A": "a", "B": "b"}, "", tmp_path)
    # then called exactly once, with every answer received, not before the last answer / the cap
    assert len(rt.synthesizer.calls) == 1
    t, ids = rt.synthesizer.calls[0]
    assert ids == expect_ids and t >= min_t
    assert (tmp_path / "assistants.md").is_file() and (tmp_path / "assistants.json").is_file()


def test_failed_dispatch_does_not_stop_the_others():
    # given a phone app that is not installed and an API assistant
    clock = VirtualClock()
    phone = FakeAssistantPhone(clock, {})
    backends = [phone_backend(clock, phone, HowtoMemory()), scripted(clock, "api", 4)]
    # when
    res = run_panel(backends, QUESTION, clock, lambda s: None)
    # then
    assert res.failed[0]["id"] == "ai_app" and [a["id"] for a in res.answers] == ["api"]


# --- synthesis rules -----------------------------------------------------------------------

def test_stance_reads_the_first_line():
    # given / when / then
    opts = {"A": "a", "B": "b"}
    assert stance_of("B안이 낫습니다.\nA안은 ...", opts) == "B"
    assert stance_of("두 안 병행을 권합니다.", opts) == "mixed"
    assert stance_of("잘 모르겠습니다.", opts) == ""


def test_rule_synthesis_orders_sections_and_cites_assistants():
    # given
    answers = [{"id": "x", "label": "X", "seconds": 3, "text": "B안"}, {"id": "y", "label": "Y", "seconds": 9, "text": "B안"},
               {"id": "z", "label": "Z", "seconds": 20, "text": "A안"}]
    # when
    out = RuleSynthesizer().synthesize(QUESTION, {"A": "a", "B": "b"}, answers)
    # then
    assert out["recommended"] == "B" and out["stances"] == {"x": "B", "y": "B", "z": "A"}
    assert out["evidence"][0].startswith("X (3초)") and any("Z" in d for d in out["differences"])


@pytest.mark.parametrize("stance,choice,expected", [
    ("B", "B", "adopted"), ("A", "B", "not"), ("mixed", "B", "partial"), ("A", "mixed", "partial"),
    ("", "B", "not"), ("B", None, "not"),
])
def test_adoption(stance, choice, expected):
    # given a stance and the teacher's choice / when / then
    assert adoption(stance, choice) == expected


# --- learned how-to memory ---------------------------------------------------------------

def test_first_run_discovers_and_saves_locators(tmp_path):
    # given an empty memory file
    clock, app, phone = phone_setup()
    memory = HowtoMemory(tmp_path / "howto.json")
    b = phone_backend(clock, phone, memory)
    # when
    b.dispatch(QUESTION)
    reply = wait_reply(b, clock)
    # then the send button (not the voice decoy) was learned, and the reply area after the reply came
    entry = HowtoMemory(tmp_path / "howto.json").get("fake-phone", "ai_app")
    assert b.timing["mode"] == "discovery" and app.sent_log == [QUESTION]
    assert entry["send"] == {"by": "id", "value": f"{PKG}:id/send_button"}
    assert entry["reply"] == {"by": "id", "value": f"{PKG}:id/message_text"}
    assert reply.text.startswith("B안을 권합니다") and b.timing["reply_detect"] == "heuristic"


def test_second_run_uses_memory_and_is_faster(tmp_path):
    # given a memory learned on a first run
    memory = HowtoMemory(tmp_path / "howto.json")
    clock, _, phone = phone_setup()
    first = phone_backend(clock, phone, memory)
    first.dispatch(QUESTION)
    wait_reply(first, clock)
    # when the same app is asked again on a new run
    clock2, app2, phone2 = phone_setup()
    second = phone_backend(clock2, phone2, HowtoMemory(tmp_path / "howto.json"))
    second.dispatch(QUESTION)
    reply = wait_reply(second, clock2)
    # then discovery is skipped, sending is faster, the reply is read from the remembered place
    assert second.timing["mode"] == "memory" and app2.sent_log == [QUESTION]
    assert second.timing["dispatch_s"] < first.timing["dispatch_s"]
    assert second.timing["reply_detect"] == "memory" and reply is not None
    runs = HowtoMemory(tmp_path / "howto.json").runs("fake-phone", "ai_app")
    assert [r["mode"] for r in runs] == ["discovery", "memory"]


def test_stale_locator_falls_back_to_discovery_once_and_updates(tmp_path):
    # given a memory from app version 1, then the app updates (element ids change)
    memory = HowtoMemory(tmp_path / "howto.json")
    clock, _, phone = phone_setup()
    b = phone_backend(clock, phone, memory)
    b.dispatch(QUESTION)
    clock2, app2, phone2 = phone_setup(ui_version=2)
    # when
    b2 = phone_backend(clock2, phone2, memory)
    b2.dispatch(QUESTION)
    # then it re-discovered once, sent once, and saved the new locator
    assert b2.timing["mode"] == "fallback" and app2.sent_log == [QUESTION]
    entry = memory.get("fake-phone", "ai_app")
    assert entry["send"]["value"].endswith("send_button_v2") and entry["fallbacks"] == 1


def test_app_that_ignores_shared_text_learns_to_type(tmp_path):
    # given an app that opens without the shared text
    clock, app, phone = phone_setup(accepts_send_text=False)
    memory = HowtoMemory()
    b = phone_backend(clock, phone, memory)
    # when
    b.dispatch(QUESTION)
    # then the question was typed and sent, and the launch method is remembered
    assert app.sent_log == [QUESTION] and ("type", PKG) in phone.ops
    assert memory.get("fake-phone", "ai_app")["launch_method"] == "launch_and_type"


def test_undiscoverable_screen_raises_and_saves_nothing():
    # given an app that never leaves its loading screen
    clock, _, phone = phone_setup(loading_dumps=99)
    memory = HowtoMemory()
    # when / then
    with pytest.raises(AssistantDispatchError):
        phone_backend(clock, phone, memory).dispatch(QUESTION)
    assert memory.get("fake-phone", "ai_app") is None


def test_heuristics_pick_send_over_voice_and_skip_question_bubble():
    # given a chat screen
    inp = UiNode(text="", class_name="android.widget.EditText", package=PKG, bounds=(0, 2100, 800, 2200))
    nodes = [UiNode(text=QUESTION, resource_id=f"{PKG}:id/msg", package=PKG, bounds=(0, 300, 1000, 500)),
             UiNode(text="답입니다. B안이 좋겠습니다, 이유는 다음과 같습니다.", resource_id=f"{PKG}:id/msg", package=PKG,
                    bounds=(0, 600, 1000, 900)),
             inp,
             UiNode(content_desc="Voice input", clickable=True, package=PKG, bounds=(810, 2100, 900, 2200)),
             UiNode(content_desc="Send", clickable=True, package=PKG, bounds=(910, 2100, 1000, 2200))]
    # when / then
    assert find_send(nodes, PKG, inp).content_desc == "Send"
    assert find_reply(nodes, PKG, QUESTION).text.startswith("답입니다")


# --- real-phone adapter (fake adb) ---------------------------------------------------------

def test_adb_assistant_phone_only_targets_configured_ai_apps():
    # given an emulator and an allowlist with one AI app (and a messenger that must be dropped)
    adb = FakeAdb()
    driver = AdbPhoneDriver(runner=adb, sleep=lambda s: None, environ={})
    phone = AdbAssistantPhone(driver, frozenset({PKG, "com.kakao.talk"}))
    # when
    phone.launch(PKG, "send_intent", "질문입니다")
    # then the SEND intent went to that package only; other targets are refused
    sent = [c for c in adb.shell_commands() if "android.intent.action.SEND" in c]
    assert sent and f"-p {PKG}" in sent[0] and "질문입니다" in sent[0]
    for bad in ("com.kakao.talk", "com.other"):
        with pytest.raises(AssistantDispatchError):
            phone.launch(bad, "send_intent", "x")
    with pytest.raises(AssistantDispatchError):
        phone.tap(UiNode(content_desc="Send", package="com.other"), PKG)


def test_adb_device_id_does_not_contain_the_serial():
    # given / when
    adb = FakeAdb(serial="emulator-5554")
    adb.props["ro.serialno"] = "SECRET123"
    phone = AdbAssistantPhone(AdbPhoneDriver(runner=adb, sleep=lambda s: None, environ={}), frozenset({PKG}))
    # then
    dev = phone.device_id()
    assert "SECRET123" not in dev and dev.startswith("sdk_gphone64_x86_64-")


def test_adb_cannot_type_korean_and_says_so():
    # given / when / then
    assert adb_input_text("hello world") == "hello%sworld"
    with pytest.raises(AssistantDispatchError, match="Korean"):
        adb_input_text("안녕")
    assert "android.intent.extra.TEXT" in send_intent_command(PKG, "a\nb")


# --- tools, approval and the event-9 flow ----------------------------------------------

def test_prepare_question_masks_student_labels_and_numbers(workspace):
    # given / when
    out = prepare_question(workspace, "학생B가 010-1234-5678 로 연락. 학생B 학부모와 상의, 학생C는?")
    # then
    assert "학생B" not in out and "학생C" not in out and "010-1234-5678" not in out
    assert out.startswith("이 학생이 ") and "이 학생 학부모과" in out and "이 학생은?" in out


class SpyRuntimeFactory:
    """A fake runtime whose backends record every dispatch."""

    def __init__(self):
        self.sent = []

    def __call__(self, tmp_path):
        rt = build_runtime(fake_answers=True, fake_phone=True, memory_path=tmp_path / "howto.json",
                           emit=lambda s: None)
        inner = rt.make_backend

        def make(s):
            b = inner(s)
            original = b.dispatch

            def dispatch(q):
                self.sent.append((s.id, q))
                original(q)
            b.dispatch = dispatch
            return b
        rt.make_backend = make
        return rt


class Recorder:
    def __init__(self, decisions):
        self.decisions, self.seen = list(decisions), []

    def decide(self, tool, args, description=""):
        self.seen.append((tool, description))
        return self.decisions.pop(0) if self.decisions else ApprovalDecision(True)


def run_event9(workspace, tmp_path, approver, spy=None):
    spy = spy or SpyRuntimeFactory()
    ctx = DemoContext(workspace, FakePhoneDriver(), RunTrace("9", {}), StateStore(), tmp_path / "out",
                      assistants=spy(tmp_path))
    from codi_demo.fake_model import ScriptedDemoChatModel

    outcomes = replay(build_agent(ScriptedDemoChatModel(), ctx), ctx, load_events(str(EVENT9)), approver)
    return ctx, outcomes, spy


def test_question_needs_approval_before_any_dispatch(workspace, tmp_path):
    # given a teacher who approves
    approver = Recorder([])
    # when
    ctx, _, spy = run_event9(workspace, tmp_path, approver)
    # then the approval card came first, showed the exact masked question and the receivers
    tool, card = approver.seen[0]
    assert tool == "ask_assistants" and "승인 전에는 아무것도 보내지 않습니다" in card
    assert "학생B" not in card and "이 학생이" in card and "ChatGPT 앱 (휴대폰 앱)" in card
    kinds = [e["type"] + ":" + e.get("tool", "") for e in ctx.trace.events]
    assert kinds.index("approval:ask_assistants") < kinds.index("tool_call:ask_assistants")
    assert {aid for aid, _ in spy.sent} == {"claude_api", "chatgpt_app", "gemini_app", "perplexity_app"}
    assert all("학생B" not in q for _, q in spy.sent)


def test_rejected_question_sends_nothing(workspace, tmp_path):
    # given a teacher who rejects the question
    ctx, outcomes, spy = run_event9(workspace, tmp_path, AutoRejecter("지금은 묻지 않음"))
    # then nothing was dispatched, no panel file exists, and the hold reason is reported
    assert spy.sent == [] and ctx.state.data["panels"] == []
    assert not (tmp_path / "out" / "assistants.md").exists()
    assert "지금은 묻지 않음" in outcomes[0].final_report
    assert ctx.state.data["decisions"][-1]["action"] == "decline"


def test_teacher_picks_another_option_and_stats_are_saved(workspace, tmp_path):
    # given approve the question, then pick option A instead of the recommended B (edit)
    picked = {}

    class PickA(Recorder):
        def decide(self, tool, args, description=""):
            self.seen.append((tool, description))
            if tool == "decide_opinion":
                picked.update(args)
                return ApprovalDecision(True, edited_args={**args, "choice": "A"})
            return ApprovalDecision(True)

    # when
    ctx, outcomes, _ = run_event9(workspace, tmp_path, PickA([]))
    # then the recommendation was B, the teacher's A was recorded with per-assistant stats
    assert picked["choice"] == "B"
    rows = {r["assistant"]: r for r in ctx.state.data["assistant_stats"]}
    assert rows["perplexity_app"]["adoption"] == "adopted" and rows["gemini_app"]["adoption"] == "partial"
    assert rows["claude_api"]["adoption"] == "not" and rows["claude_api"]["seconds"] == 8
    assert all(r["answered"] and r["category"] == "복습 방식" for r in rows.values())
    assert ctx.state.data["decisions"][-1]["action"] == "adopt"
    record = json.loads((tmp_path / "out" / "assistants.json").read_text(encoding="utf-8"))
    assert record["decision"]["choice"] == "A"
    assert ctx.state.assistant_stats_summary()["perplexity_app"]["adopted"] == 1


def test_rejected_decision_records_nothing_adopted(workspace, tmp_path):
    # given approve the question, reject every option
    approver = Recorder([ApprovalDecision(True), ApprovalDecision(False, "학생과 먼저 상담")])
    # when
    ctx, outcomes, _ = run_event9(workspace, tmp_path, approver)
    # then
    assert {r["adoption"] for r in ctx.state.data["assistant_stats"]} == {"not"}
    assert ctx.state.panel("Q-1")["decision"]["decision"] == "rejected"
    assert ctx.state.data["decisions"][-1]["action"] == "decline"
    assert "학생과 먼저 상담" in outcomes[0].final_report


def test_event9_end_to_end_answers_in_order_then_synthesis(workspace, tmp_path):
    # given the fake runtime (scripted answers, simulated phone)
    ctx, outcomes, _ = run_event9(workspace, tmp_path, AutoApprover())
    # when reading the panel document
    md = (tmp_path / "out" / "assistants.md").read_text(encoding="utf-8")
    # then answers come in arrival order, the 60 s status line is there, synthesis follows in order
    order = [md.index(f"{i}. ") for i in range(1, 5)]
    assert order == sorted(order) and "1. Claude (API) — 8초" in md and "[60초]" in md
    heads = [md.index(h) for h in ("### 결론", "### 공통", "### 차이", "### 추천", "### 근거")]
    assert heads == sorted(heads) and md.index("## 도착 순서") < heads[0]
    assert "가상 시간" in md and ctx.trace.summary()["triggers"][0]["outcome"] == "acted"
    panel_ev = next(e for e in ctx.trace.events if e["type"] == "assistants_panel")
    assert [label for label, _ in panel_ev["arrival"]][0] == "Claude (API)"


def test_interactive_choice_approve_pick_or_reject():
    # given scripted keyboard answers
    args = {"panel_id": "Q-1", "choice": "B", "options": {"A": "a", "B": "b"}, "reason": ""}

    def ask(*answers):
        it = iter(answers)
        return InteractiveApprover(input_fn=lambda q: next(it), print_fn=lambda *a: None).decide("decide_opinion", args)
    # when / then
    assert ask("y") == ApprovalDecision(True, "")
    picked = ask("?", "a")
    assert picked.edited_args["choice"] == "A"
    assert picked.to_hitl("decide_opinion") == {"type": "edit", "edited_action": {
        "name": "decide_opinion", "args": {**args, "choice": "A"}}}
    assert ask("n", "", "상담 후") == ApprovalDecision(False, "상담 후")


def test_cli_second_run_is_faster_thanks_to_howto_memory(tmp_path, monkeypatch, capsys):
    # given two fake runs of event 9 sharing one how-to memory file
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    base = ["watch", "--events", str(EVENT9), "--fake-model", "--fake-phone", "--auto-approve",
            "--runs-dir", str(tmp_path / "runs"), "--howto-memory", str(tmp_path / "howto.json")]
    # when
    assert main(base + ["--case", "first", "--reset-howto", "--state", str(tmp_path / "s1.json"),
                        "--out-dir", str(tmp_path / "o1")]) == 0
    assert main(base + ["--case", "second", "--state", str(tmp_path / "s2.json"), "--out-dir", str(tmp_path / "o2")]) == 0
    # then the second run sent by memory, faster, and the timing table shows both
    second = json.loads((tmp_path / "o2" / "assistants.json").read_text(encoding="utf-8"))
    first = json.loads((tmp_path / "o1" / "assistants.json").read_text(encoding="utf-8"))
    phone_first = {d["id"]: d for d in first["dispatch"] if d["mode"] != "scripted"}
    phone_second = {d["id"]: d for d in second["dispatch"] if d["mode"] != "scripted"}
    assert {d["mode"] for d in phone_first.values()} == {"discovery"}
    assert {d["mode"] for d in phone_second.values()} == {"memory"}
    assert all(phone_second[k]["dispatch_s"] < phone_first[k]["dispatch_s"] for k in phone_first)
    table = (tmp_path / "o2" / "howto_timing.md").read_text(encoding="utf-8")
    assert "| ChatGPT 앱 | 2 | discovery |" in table and "memory" in table
    log = json.loads(next((tmp_path / "runs").glob("*_second.json")).read_text(encoding="utf-8"))
    assert log["meta"]["assistants_time"].startswith("virtual")
    assert "1. Claude (API) — 8초" in capsys.readouterr().out


def test_langsmith_annotation_is_a_no_op_without_tracing(monkeypatch):
    # given no tracing env / when / then
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    assert annotate_langsmith({"x": 1}) is False


def test_compose_outgoing_includes_context_and_options():
    # given a question with context and two options
    from codi_demo.assistants.panel import compose_outgoing
    # when the outgoing text is built
    text = compose_outgoing("A안과 B안 중 어느 쪽?", {"A": "예시 복습", "B": "그래프 설명"}, "중3 수학")
    # then every part the approval card shows is in it
    assert text.splitlines() == ["A안과 B안 중 어느 쪽?", "맥락: 중3 수학", "A안: 예시 복습", "B안: 그래프 설명"]
