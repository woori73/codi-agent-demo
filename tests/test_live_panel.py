"""Live panel (`watch --panel`): out/<case>/panel.html is written and updated during the run,
HTML in answers is escaped, and no secret or phone serial ever reaches the page."""

import json
from pathlib import Path

from codi_demo.approval import ApprovalDecision, AutoApprover
from codi_demo.cli import main
from codi_demo.live_panel import LivePanel, PanelApprover, render_html, scrub, secret_values

EVENTS = Path(__file__).resolve().parents[1] / "data" / "events"


def _panel(tmp_path, environ=None):
    return LivePanel(tmp_path, "t", "가짜 실행 · 가상 시간", environ=environ or {})


def test_panel_is_written_on_creation_and_refreshes_until_finished(tmp_path):
    # given / when
    panel = _panel(tmp_path)
    page = panel.html_path.read_text(encoding="utf-8")
    # then: a self-contained Korean page that reloads every second, with no external resources
    assert "코디 · LangChain판" in page and 'lang="ko"' in page
    assert 'http-equiv="refresh" content="1"' in page
    assert "모든 단계는 LangSmith에 기록됩니다" in page
    assert "http://" not in page and "https://" not in page
    assert "data:image/png;base64," in page  # the Codi logo is embedded
    # when the run ends
    panel.finish()
    # then the page stops refreshing
    assert 'http-equiv="refresh"' not in panel.html_path.read_text(encoding="utf-8")


def test_panel_follows_event_todos_approval_answers_synthesis_and_decision(tmp_path):
    # given
    panel = _panel(tmp_path)
    # when the run reports each step
    panel.on_trace_event({"type": "trigger", "input_event": {"type": "ask_opinions", "at": "2026-12-15T20:00",
                                                             "question": "A안 vs B안?"}})
    panel.on_trace_event({"type": "plan", "todos": [{"content": "맥락 확인", "status": "in_progress"}]})
    approver = PanelApprover(AutoApprover(), panel)
    seen = {}

    class Peek:
        def decide(self, tool, args, description=""):
            seen["during"] = json.loads(panel.json_path.read_text(encoding="utf-8"))
            return ApprovalDecision(True)

    approver.inner = Peek()
    approver.decide("ask_assistants", {"question": "q"}, "비서들에게 질문 보내기 승인 필요")
    panel.on_assistants("progress", {"panel_id": "Q-1", "question": "q", "waiting": ["Gemini 앱"],
                                     "answers": [{"order": 1, "label": "Claude (API)", "seconds": 8, "text": "B안"}],
                                     "status_line": "[60초] 1/2 도착 · 대기 중: Gemini 앱"})
    panel.on_assistants("record", {"panel_id": "Q-1", "question": "q", "options": {"B": "그림"},
                                   "answers": [{"order": 1, "label": "Claude (API)", "seconds": 8, "text": "B안"}],
                                   "status_line": "[60초] 1/2 도착 · 대기 중: Gemini 앱",
                                   "synthesis": {"conclusion": "B안 쪽이 많음"},
                                   "howto_timing": [{"label": "ChatGPT 앱", "runs": 2, "first_mode": "discovery",
                                                     "first_s": 10.3, "latest_mode": "memory", "latest_s": 3.1,
                                                     "speedup": 3.3}]})
    panel.on_trace_event({"type": "panel_decision", "choice": "B", "reason": "", "adoption": {"Claude (API)": "adopted"}})
    # then the card was on the panel while the console was waiting, and every part is shown
    assert seen["during"]["approvals"][0]["status"] == "pending"
    assert seen["during"]["stage"] == "approve"
    page = panel.html_path.read_text(encoding="utf-8")
    for text in ("여러 AI 비서에게 의견 묻기", "맥락 확인", "AI 비서들에게 질문 보내기", "승인됨", "[60초] 1/2 도착",
                 "B안 쪽이 많음", "채택: <b>B</b>", "x3.3", "익힌 방법"):
        assert text in page, text


def test_answers_with_html_are_escaped(tmp_path):
    # given an assistant answer containing markup
    panel = _panel(tmp_path)
    evil = '<script>alert(1)</script><img src=x onerror="x()">'
    # when
    panel.on_assistants("progress", {"panel_id": "Q-1", "question": "q", "waiting": [],
                                     "answers": [{"order": 1, "label": "<b>앱</b>", "seconds": 3, "text": evil}]})
    page = panel.html_path.read_text(encoding="utf-8")
    # then it is shown as text, never as markup
    assert evil not in page and "<b>앱</b>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert page.count("<script>") == 1  # only the panel's own scroll keeper


def test_no_secret_or_phone_serial_reaches_the_panel(tmp_path):
    # given secrets in the environment and an answer that echoes them
    env = {"ANTHROPIC_API_KEY": "sk-ant-secret-123", "LANGSMITH_API_KEY": "lsv2_secret_456",
           "CODI_DEMO_DEVICE_SERIAL": "R5CX12AB34", "PATH": "/usr/bin"}
    panel = _panel(tmp_path, env)
    # when
    panel.on_assistants("progress", {"panel_id": "Q-1", "waiting": [], "question": "기기 R5CX12AB34",
                                     "answers": [{"order": 1, "label": "x", "seconds": 1,
                                                  "text": "키 sk-ant-secret-123 / lsv2_secret_456 / 010-0000-1234"}]})
    # then neither the page nor the JSON carries them
    for path in (panel.html_path, panel.json_path):
        text = path.read_text(encoding="utf-8")
        for secret in ("sk-ant-secret-123", "lsv2_secret_456", "R5CX12AB34", "010-0000-1234"):
            assert secret not in text
    assert "/usr/bin" not in secret_values(env)


def test_scrub_keeps_dates_and_seconds():
    # given / when
    out = scrub({"at": "2026-12-15T20:00", "s": "35초", "n": 8}, [])
    # then
    assert out == {"at": "2026-12-15T20:00", "s": "35초", "n": 8}


def test_render_html_without_logo_uses_fallback():
    # given / when
    page = render_html({"title": "코디 · LangChain판", "case": "c", "mode": "m", "done": True, "stage": "done"})
    # then
    assert 'class="logo fallback"' in page


def test_watch_with_panel_writes_panel_from_a_fake_run(tmp_path, monkeypatch):
    # given
    monkeypatch.delenv("LANGSMITH_TRACING", raising=False)
    out = tmp_path / "out"
    # when
    code = main(["watch", "--events", str(EVENTS / "9_ask_assistants.jsonl"), "--fake-model", "--fake-phone",
                 "--auto-approve", "--panel", "--case", "p", "--runs-dir", str(tmp_path),
                 "--state", str(tmp_path / "state.json"), "--out-dir", str(out),
                 "--howto-memory", str(tmp_path / "howto.json")])
    # then the finished panel shows answers in arrival order, the 종합의견 and the decision
    assert code == 0
    state = json.loads((out / "panel.json").read_text(encoding="utf-8"))
    assert state["done"] is True
    assert [a["order"] for a in state["assistants"]["answers"]] == [1, 2, 3, 4]
    assert state["assistants"]["synthesis"]["conclusion"]
    assert state["assistants"]["decision"]["choice"]
    assert [c["status"] for c in state["approvals"]] == ["approved", "approved"]
    page = (out / "panel.html").read_text(encoding="utf-8")
    assert "가상 시간" in page and "종합 의견" in page


def test_wide_layout_puts_answers_in_the_middle_and_synthesis_on_the_right():
    # given a finished ask-opinions run
    state = {"title": "코디 · LangChain판", "case": "c", "mode": "실제 실행", "done": True, "updated_at": "",
             "stage": "done", "event": {"type": "ask_opinions", "title": "여러 AI 비서에게 의견 묻기", "at": "",
                                        "summary": "", "outcome": ""},
             "todos": [], "approvals": [{"title": "질문 보내기", "status": "approved", "body": "q"}],
             "activity": ["판단 기록"], "history": [], "error": None,
             "assistants": {"answers": [{"order": 1, "label": "Claude (API)", "seconds": 6, "text": "**B안이 낫습니다.**"}],
                            "synthesis": {"conclusion": "B안"}}}
    # when
    page = render_html(state)
    # then three columns: event+card+activity | answers | synthesis
    cols = page.split('<div class="col">')[1:]
    assert len(cols) == 3
    assert "질문 보내기" in cols[0] and "판단 기록" in cols[0] and "도착 순서" in cols[1] and "종합 의견" in cols[2]
    assert "grid-template-columns:repeat(3" in page
    assert "**" not in cols[1] and "B안이 낫습니다." in cols[1]


def test_wide_layout_without_assistants_puts_approval_cards_in_the_middle():
    # given a grading run with an approval card and no assistants
    state = {"title": "t", "case": "c", "mode": "m", "done": False, "updated_at": "", "stage": "approve",
             "event": {"type": "graded_sheet_arrived", "title": "채점지 도착", "at": "", "summary": "", "outcome": ""},
             "todos": [{"content": "워크시트", "status": "pending"}],
             "approvals": [{"title": "캘린더 추가", "status": "pending", "body": "b"}],
             "activity": ["읽기"], "history": [], "error": None}
    # when
    cols = render_html(state).split('<div class="col">')[1:]
    # then
    assert "워크시트" in cols[0] and "캘린더 추가" in cols[1] and "읽기" in cols[2]


def test_timed_out_assistant_shows_only_as_no_answer():
    # given a record where Grok was still waiting, then timed out, and the decision lists it as not adopted
    state = {"assistants": {"question": "q", "waiting": ["Grok 앱"],
                            "answers": [{"order": 1, "label": "Claude (API)", "seconds": 3, "text": "B안"}],
                            "status_line": "[60초] 1/2 도착 · 대기 중: Grok 앱",
                            "timed_out": [{"label": "Grok 앱"}],
                            "options": {"B": "그림"},
                            "decision": {"choice": "B", "adoption": {"Claude (API)": "adopted", "Grok 앱": "not"}}}}
    # when the page is rendered
    page = render_html(state)
    # then Grok appears only as timed out with no answer, never as waiting or not adopted
    assert "시간 초과 (3분) · 답변 없음: Grok 앱" in page
    assert "Grok 앱 · 시간 초과 · 답변 없음" in page
    assert "대기 중: Grok" not in page
    assert "Grok 앱 · 미채택" not in page
    assert "Claude (API) · 채택" in page
