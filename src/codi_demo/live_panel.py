"""Live panel for the video (`watch --panel`): out/<case>/panel.html, refreshed every second.

The run pushes what happens (input event, write_todos plan, approval cards, assistant answers in
arrival order, 60 s status, 종합의견, decision, how-to timing) into one state dict. On every change
the whole page is rendered again in Python and written atomically to panel.html (state also to
panel.json). The page reloads itself every second, so it works by just opening the file in a
browser: no server, no fetch (file:// blocks it), no external resources. Approval itself still
happens in the console; the panel only shows the cards.

Every string is HTML-escaped, phone-number-like digits are masked, and the values of secret
environment variables (API keys, device serial) are removed before anything is written.
"""

from __future__ import annotations

import base64
import html
import json
import os
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from .approval import ApprovalDecision, Approver
from .data import KST
from .redact import mask_numbers

TITLE = "코디 · LangChain판"
ASSETS_DIR = Path(__file__).resolve().parents[2] / "assets"
SECRET_ENV_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_SERIAL")

EVENT_TITLES = {
    "graded_sheet_arrived": "채점지 도착",
    "regrade_corrected": "채점 정정",
    "exam_date_changed": "시험 날짜 변경",
    "exam_date_announced": "시험 날짜 발표",
    "scheduled_check": "정기 점검",
    "ask_opinions": "여러 AI 비서에게 의견 묻기",
}
TOOL_TITLES = {
    "add_calendar_event": "캘린더에 복습 시간 넣기",
    "remove_calendar_event": "캘린더 일정 지우기",
    "prepare_message": "학부모 문자 작성 화면 열기 (보내지 않음)",
    "ask_assistants": "AI 비서들에게 질문 보내기",
    "decide_opinion": "종합 의견 보고 결정하기",
}
TOOL_ACTIVITY = {
    "get_previous_state": "이전 기록 확인",
    "read_graded_sheet": "채점지 읽기",
    "get_learning_history": "학습 기록 읽기",
    "read_calendar": "캘린더 확인",
    "read_phone_screen": "휴대폰 화면 확인",
    "write_review_plan": "복습 계획 문서 저장",
    "record_decision": "판단 기록",
    **TOOL_TITLES,
}
STAGES = (("detect", "감지"), ("judge", "판단"), ("approve", "승인"), ("act", "실행"))
TODO_MARK = {"completed": "✓", "in_progress": "●", "pending": "○"}


def secret_values(environ: Mapping[str, str] | None = None) -> list[str]:
    """Values that must never appear on the panel: API keys, tokens, the phone serial."""
    env = os.environ if environ is None else environ
    vals = {v for k, v in env.items() if k.upper().endswith(SECRET_ENV_SUFFIXES) and v and len(v) >= 4}
    return sorted(vals, key=len, reverse=True)


def scrub(obj: Any, secrets: list[str]) -> Any:
    """Recursively mask phone-number-like digits and remove secret values from every string."""
    if isinstance(obj, str):
        for s in secrets:
            obj = obj.replace(s, "[가림]")
        return mask_numbers(obj)
    if isinstance(obj, dict):
        return {k: scrub(v, secrets) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(v, secrets) for v in obj]
    return obj


def _logo_data_uri() -> str:
    path = ASSETS_DIR / "codi_logo.png"
    if not path.is_file():
        return ""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def _event_summary(event: dict[str, Any]) -> str:
    t = event.get("type", "")
    if t == "ask_opinions":
        return str(event.get("question", ""))
    if t == "graded_sheet_arrived":
        return f"채점지 {Path(str(event.get('file', ''))).name}"
    if t == "regrade_corrected":
        return f"{Path(str(event.get('file', ''))).name} {event.get('no', '')}번 — {event.get('note', '')}"
    if t in ("exam_date_changed", "exam_date_announced"):
        return f"{event.get('subject', '')} 시험 → {event.get('new_date', '')} {event.get('note', '')}".strip()
    return str(event.get("note", ""))


class LivePanel:
    """Collects the run's state and rewrites out/<case>/panel.html (+ panel.json) on every change."""

    def __init__(self, out_dir: str | Path, case: str, mode: str, langsmith: dict[str, Any] | None = None,
                 environ: Mapping[str, str] | None = None) -> None:
        self.out_dir = Path(out_dir)
        self.html_path = self.out_dir / "panel.html"
        self.json_path = self.out_dir / "panel.json"
        self.secrets = secret_values(environ)
        self.logo = _logo_data_uri()
        ls = langsmith or {}
        self.state: dict[str, Any] = {
            "title": TITLE, "case": case, "mode": mode, "done": False, "updated_at": "",
            "langsmith": {"on": bool(ls.get("langsmith_tracing")), "project": ls.get("langsmith_project") or ""},
            "stage": "", "event": None, "history": [], "todos": [], "approvals": [], "activity": [],
            "assistants": None,
        }
        self.write()

    # --- inputs -----------------------------------------------------------------------
    def on_trace_event(self, ev: dict[str, Any]) -> None:
        """RunTrace listener."""
        st, kind = self.state, ev.get("type")
        if kind == "trigger":
            if st["event"] is not None:
                st["history"].append(st["event"])
            e = ev.get("input_event") or {}
            st["event"] = {"type": e.get("type", ""), "title": EVENT_TITLES.get(e.get("type", ""), e.get("type", "")),
                           "at": e.get("at", ""), "summary": _event_summary(e), "outcome": "", "report": ""}
            st.update(stage="detect", todos=[], approvals=[], activity=[])
        elif kind == "plan":
            st["todos"] = [{"content": str(t.get("content", "")), "status": str(t.get("status", "pending"))}
                           for t in (ev.get("todos") or []) if isinstance(t, dict)]
            self._stage("judge")
        elif kind == "tool_call":
            tool = ev.get("tool", "")
            st["activity"] = (st["activity"] + [TOOL_ACTIVITY.get(tool, tool)])[-8:]
            if tool not in TOOL_TITLES:
                self._stage("judge")
        elif kind == "subagent":
            st["activity"] = (st["activity"] + [f"하위 에이전트 {ev.get('subagent', '')}: 워크시트 초안"])[-8:]
        elif kind == "decision":
            st["activity"] = (st["activity"] + [f"판단: {ev.get('action', '')} — {ev.get('reason', '')}"])[-8:]
            self._stage("judge")
        elif kind == "panel_decision":
            a = st.get("assistants")
            if a is not None:
                a["decision"] = {"choice": ev.get("choice", ""), "reason": ev.get("reason", ""),
                                 "adoption": ev.get("adoption") or {}}
        elif kind == "trigger_result" and st["event"] is not None:
            st["event"]["outcome"] = "개입함" if ev.get("outcome") == "acted" else "개입 없음 (조용히 기록만)"
            st["event"]["report"] = str(ev.get("report", ""))
            st["stage"] = "done"
        else:
            return
        self.write()

    def on_assistants(self, kind: str, data: dict[str, Any]) -> None:
        """PanelRuntime observer: answers in arrival order while waiting, then the full record."""
        a = self.state.get("assistants")
        if a is None or a.get("panel_id") != data.get("panel_id"):
            a = {"panel_id": data.get("panel_id"), "synthesis": None, "decision": None, "howto_timing": [],
                 "sent_to": [], "options": {}}
            self.state["assistants"] = a
        a.update({k: data.get(k) for k in ("question", "answers", "status_line", "failed", "timed_out",
                                           "virtual_time")})
        if kind == "progress":
            a["waiting"] = data.get("waiting") or []
        elif kind == "record":
            a.update(waiting=[], synthesis=data.get("synthesis"), howto_timing=data.get("howto_timing") or [],
                     sent_to=data.get("sent_to_labels") or [], options=data.get("options") or {},
                     total_seconds=data.get("total_seconds"))
        self.write()

    def card_opened(self, tool: str, args: dict[str, Any], description: str) -> int:
        self.state["approvals"].append({"tool": tool, "title": TOOL_TITLES.get(tool, tool),
                                        "body": description or json.dumps(args, ensure_ascii=False, indent=2),
                                        "status": "pending", "reason": "", "choice": ""})
        self._stage("approve")
        self.write()
        return len(self.state["approvals"]) - 1

    def card_closed(self, index: int, decision: ApprovalDecision) -> None:
        card = self.state["approvals"][index]
        card["status"] = "approved" if decision.approved else "rejected"
        card["reason"] = decision.reason if not decision.approved else ""
        if decision.edited_args:
            card["choice"] = str(decision.edited_args.get("choice", ""))
        self.state["stage"] = "act" if decision.approved else "judge"
        self.write()

    def finish(self, error: str | None = None) -> None:
        """Stop refreshing; the last event stays on screen."""
        self.state.update(done=True, stage="done", error=error or "")
        self.write()

    def _stage(self, stage: str) -> None:
        order = [s for s, _ in STAGES]
        cur = self.state["stage"]
        if cur in order and stage in order and order.index(stage) < order.index(cur) and cur != "approve":
            return  # do not step back after an approval was answered
        self.state["stage"] = stage

    # --- output -----------------------------------------------------------------------
    def write(self) -> None:
        self.state["updated_at"] = datetime.now(KST).strftime("%H:%M:%S")
        safe = scrub(self.state, self.secrets)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        for path, text in ((self.json_path, json.dumps(safe, ensure_ascii=False, indent=2)),
                           (self.html_path, render_html(safe, self.logo))):
            tmp = path.with_suffix(path.suffix + ".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(path)


class PanelApprover:
    """Shows each approval request as a card on the panel; the decision is still made in the console."""

    def __init__(self, inner: Approver, panel: LivePanel) -> None:
        self.inner = inner
        self.panel = panel

    def decide(self, tool: str, args: dict[str, Any], description: str = "") -> ApprovalDecision:
        idx = self.panel.card_opened(tool, args, description)
        decision = self.inner.decide(tool, args, description)
        self.panel.card_closed(idx, decision)
        return decision


# --- rendering ------------------------------------------------------------------------------

def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _section(title: str, body: str, extra_class: str = "") -> str:
    return f'<section class="card {extra_class}"><h2>{_e(title)}</h2>{body}</section>'


def _stepper(stage: str) -> str:
    order = [s for s, _ in STAGES]
    idx = len(order) if stage == "done" else (order.index(stage) if stage in order else -1)
    items = []
    for i, (_, label) in enumerate(STAGES):
        cls = "done" if i < idx else ("now" if i == idx else "")
        items.append(f'<li class="{cls}"><span class="dot"></span>{_e(label)}</li>')
    return f'<ol class="steps" aria-label="진행 단계">{"".join(items)}</ol>'


def _assistants_html(a: dict[str, Any]) -> str:
    parts = []
    if a.get("question"):
        parts.append(f'<p class="muted small">보낸 질문 (나간 문장 그대로)</p><p class="quote">{_e(a["question"])}</p>')
    answers = a.get("answers") or []
    if answers:
        rows = "".join(
            f'<li><div class="ans-head"><span class="ord">{_e(x.get("order"))}</span>'
            f'<b>{_e(x.get("label"))}</b><span class="sec">{_e(x.get("seconds"))}초</span></div>'
            f'<p>{_e(str(x.get("text") or "").replace("**", ""))}</p></li>' for x in answers)
        parts.append(f'<ol class="answers">{rows}</ol>')
    else:
        parts.append('<p class="muted">아직 도착한 답이 없습니다.</p>')
    timed = {t.get("label") for t in a.get("timed_out") or []}
    waiting = [w for w in a.get("waiting") or [] if w not in timed]
    if waiting:
        parts.append(f'<p class="waiting"><span class="pulse"></span>대기 중: {_e(", ".join(waiting))}</p>')
    if a.get("status_line") and not timed:
        parts.append(f'<p class="status">{_e(a["status_line"])}</p>')
    for f in a.get("failed") or []:
        parts.append(f'<p class="warn">보내지 못함: {_e(f.get("label"))} — {_e(f.get("error"))}</p>')
    for t in a.get("timed_out") or []:
        parts.append(f'<p class="warn">시간 초과 (3분) · 답변 없음: {_e(t.get("label"))}</p>')
    if a.get("virtual_time"):
        parts.append('<p class="muted small">가상 시간 (가짜 실행: 스크립트 답 · 가상 휴대폰)</p>')
    return "".join(parts)


def _synthesis_html(syn: dict[str, Any]) -> str:
    out = []
    for key, title in (("conclusion", "결론"), ("common", "공통"), ("differences", "차이"),
                       ("recommendation", "추천"), ("evidence", "근거")):
        val = syn.get(key)
        if not val:
            continue
        body = (f'<ul>{"".join(f"<li>{_e(v)}</li>" for v in val)}</ul>' if isinstance(val, list)
                else f"<p>{_e(val)}</p>")
        out.append(f'<div class="syn"><h3>{_e(title)}</h3>{body}</div>')
    if syn.get("method"):
        out.append(f'<p class="muted small">종합 방법: {_e(syn["method"])}</p>')
    return "".join(out)


def _decision_html(dec: dict[str, Any], options: dict[str, Any], timed_out: set[str] = frozenset()) -> str:
    choice = dec.get("choice") or ""
    if choice:
        text = options.get(choice, "두 안 병행" if choice == "mixed" else "")
        head = f'<p class="big">채택: <b>{_e(choice)}</b>{" — " + _e(text) if text else ""}</p>'
    else:
        head = f'<p class="big">모두 거절 — 사유: {_e(dec.get("reason") or "-")}</p>'
    adoption = dec.get("adoption") or {}
    words = {"adopted": "채택", "partial": "부분 반영", "not": "미채택"}
    chips = "".join(f'<span class="chip {_e(v)}">{_e(k)} · {_e("시간 초과 · 답변 없음" if k in timed_out else words.get(v, v))}</span>'
                    for k, v in adoption.items())
    return head + (f'<div class="chips">{chips}</div>' if chips else "")


def _timing_html(rows: list[dict[str, Any]], virtual: bool) -> str:
    mode = {"discovery": "화면 보고 찾음", "memory": "익힌 방법", "fallback": "다시 찾음"}
    body = "".join(
        f"<tr><td>{_e(r.get('label'))}</td><td>{_e(r.get('runs'))}</td>"
        f"<td>{_e(mode.get(r.get('first_mode'), r.get('first_mode')))} {_e(r.get('first_s'))}초</td>"
        f"<td>{_e(mode.get(r.get('latest_mode'), r.get('latest_mode')))} {_e(r.get('latest_s'))}초</td>"
        f"<td>{_e(('x' + str(r['speedup'])) if r.get('speedup') else '-')}</td></tr>" for r in rows)
    unit = "가상 시간 (가짜 실행)" if virtual else "실제 휴대폰"
    return (f'<div class="tablewrap"><table><thead><tr><th>앱</th><th>횟수</th><th>1회차 보내기</th>'
            f'<th>최근 보내기</th><th>빨라짐</th></tr></thead><tbody>{body}</tbody></table></div>'
            f'<p class="muted small">단위: 초, {_e(unit)}, 질문 전송 시간(응답 대기 제외) · 처음엔 화면을 읽어 입력칸·보내기 버튼을 찾고, '
            f'다음부터는 익힌 위치로 바로 실행합니다.</p>')


def render_html(state: dict[str, Any], logo_uri: str = "") -> str:
    """The whole page. `state` must already be scrubbed; every value is escaped here."""
    left, middle, right = [], [], []
    sec = left
    ev = state.get("event")
    if ev:
        outcome = f'<p class="outcome">{_e(ev["outcome"])}</p>' if ev.get("outcome") else ""
        sec.append(_section("지금 이벤트", f'<p class="ev-title">{_e(ev["title"])}</p>'
                            f'<p class="muted small">{_e(ev["at"])}</p><p>{_e(ev["summary"])}</p>{outcome}', "event"))
    else:
        sec.append(_section("지금 이벤트", '<p class="muted">이벤트를 기다리는 중…</p>'))
    if state.get("error"):
        sec.append(_section("실행 중단", f'<p class="warn">{_e(state["error"])}</p>'))
    if state.get("todos"):
        items = "".join(f'<li class="{_e(t["status"])}"><span class="mark">{TODO_MARK.get(t["status"], "○")}</span>'
                        f'{_e(t["content"])}</li>' for t in state["todos"])
        sec.append(_section("할 일 (write_todos)", f'<ul class="todos">{items}</ul>'))
    a = state.get("assistants")
    asking = bool(a) or (ev or {}).get("type") == "ask_opinions"
    sec = left if asking else middle
    for card in state.get("approvals") or []:
        status = {"pending": '<span class="badge wait">콘솔에서 승인을 기다리는 중</span>',
                  "approved": '<span class="badge ok">승인됨</span>',
                  "rejected": f'<span class="badge no">보류 — {_e(card.get("reason"))}</span>'}[card["status"]]
        choice = f'<p class="small">선생님 선택: <b>{_e(card["choice"])}</b></p>' if card.get("choice") else ""
        sec.append(f'<section class="card approval {_e(card["status"])}"><div class="appr-head">'
                   f'<h2>승인 카드 · {_e(card["title"])}</h2>{status}</div>'
                   f'<pre>{_e(card["body"])}</pre>{choice}'
                   f'<p class="muted small">승인 전에는 아무것도 실행하지 않습니다.</p></section>')
    if a:
        middle.append(_section("AI 비서들의 답 (도착 순서)", _assistants_html(a)))
        if a.get("synthesis"):
            right.append(_section("종합 의견", _synthesis_html(a["synthesis"]), "synthesis"))
        if a.get("decision"):
            middle.append(_section("선생님 결정", _decision_html(a["decision"], a.get("options") or {},
                                                           {t.get("label") for t in a.get("timed_out") or []})))
        if a.get("howto_timing"):
            middle.append(_section("빨리 익히기 — 휴대폰 비서 앱 다루기 시간", _timing_html(a["howto_timing"],
                                                                            bool(a.get("virtual_time")))))
    sec = left if asking else right
    if state.get("activity"):
        items = "".join(f"<li>{_e(x)}</li>" for x in state["activity"])
        sec.append(_section("진행 기록", f'<ul class="activity">{items}</ul>'))
    if state.get("history"):
        items = "".join(f'<li><b>{_e(h["title"])}</b> <span class="muted">{_e(h["at"])}</span> — '
                        f'{_e(h.get("outcome") or "처리 중")}</li>' for h in reversed(state["history"]))
        sec.append(_section("지난 이벤트", f'<ul class="history">{items}</ul>'))

    ls = state.get("langsmith") or {}
    ls_note = (f"이번 실행: 켜짐 · 프로젝트 {_e(ls.get('project'))}" if ls.get("on")
               else "이번 실행: 꺼짐 (LANGSMITH 키를 넣으면 기록)")
    live = ('<span class="live"><span class="pulse"></span>실시간</span>' if not state.get("done")
            else '<span class="live off">실행 끝</span>')
    logo = (f'<img class="logo" src="{logo_uri}" alt="코디" width="40" height="40">' if logo_uri
            else '<span class="logo fallback">코</span>')
    refresh = "" if state.get("done") else '<meta http-equiv="refresh" content="1">'
    return f"""<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
{refresh}
<title>코디 · LangChain판</title>
<style>{CSS}</style>
</head>
<body>
<main>
<header>
  {logo}
  <div class="h-text"><h1>{_e(state.get("title"))}</h1>
  <p class="muted small">{_e(state.get("case"))} · <span class="mode">{_e(state.get("mode"))}</span></p></div>
  {live}
</header>
{_stepper(state.get("stage", ""))}
<div class="cols"><div class="col">{"".join(left)}</div><div class="col">{"".join(middle)}</div>
<div class="col">{"".join(right)}</div></div>
<footer>
  <p><b>모든 단계는 LangSmith에 기록됩니다</b></p>
  <p class="muted small">{ls_note} · 갱신 {_e(state.get("updated_at"))}</p>
</footer>
</main>
<script>{SCROLL_JS}</script>
</body>
</html>
"""


SCROLL_JS = """
(function(){try{var k='codi-panel-scroll';var y=sessionStorage.getItem(k);
if(y!==null){window.scrollTo(0,parseInt(y,10)||0);}
window.addEventListener('pagehide',function(){try{sessionStorage.setItem(k,String(window.scrollY));}catch(e){}});
}catch(e){}})();
"""

CSS = """
:root{--bg:#faf9f5;--card:#ffffff;--text:#1f1e1d;--muted:#6b6862;--line:#e8e5dc;--accent:#2f8a64;
--accent-soft:#e7f3ec;--clay:#c96442;--clay-soft:#f8ebe5;--warn:#b54708;--ok:#2f8a64;--no:#b42318;--code:#f3f1ea}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#262624;--card:#30302e;--text:#f0eee6;
--muted:#a8a59c;--line:#45443f;--accent:#5cc092;--accent-soft:#2b3b33;--clay:#e08a6a;--clay-soft:#43322b;
--warn:#f0a35e;--ok:#5cc092;--no:#f07a6e;--code:#262624}}
:root[data-theme="dark"]{--bg:#262624;--card:#30302e;--text:#f0eee6;--muted:#a8a59c;--line:#45443f;--accent:#5cc092;
--accent-soft:#2b3b33;--clay:#e08a6a;--clay-soft:#43322b;--warn:#f0a35e;--ok:#5cc092;--no:#f07a6e;--code:#262624}
*{box-sizing:border-box}
html,body{margin:0;background:var(--bg);color:var(--text)}
body{font-family:"Pretendard","Apple SD Gothic Neo","Malgun Gothic","Noto Sans KR",system-ui,-apple-system,"Segoe UI",sans-serif;
font-size:15px;line-height:1.6;-webkit-font-smoothing:antialiased;word-break:keep-all;overflow-wrap:anywhere}
main{max-width:760px;margin:0 auto;padding:20px 16px 40px}
header{display:flex;align-items:center;gap:12px;margin-bottom:14px}
.logo{width:40px;height:40px;border-radius:10px;flex:none}
.logo.fallback{display:grid;place-items:center;background:var(--accent);color:#fff;font-weight:700}
.h-text{flex:1;min-width:0}
h1{font-size:20px;margin:0;letter-spacing:-0.01em}
h2{font-size:13px;font-weight:600;color:var(--muted);margin:0 0 8px;letter-spacing:0.01em}
h3{font-size:13px;margin:0 0 2px;color:var(--accent)}
p{margin:4px 0}
.muted{color:var(--muted)}.small{font-size:13px}
.mode{color:var(--clay);font-weight:600}
.live{display:inline-flex;align-items:center;gap:6px;font-size:12px;color:var(--accent);
border:1px solid var(--line);border-radius:999px;padding:3px 10px;background:var(--card);white-space:nowrap}
.live.off{color:var(--muted)}
.pulse{width:8px;height:8px;border-radius:50%;background:var(--accent);display:inline-block;animation:p 1.2s ease-in-out infinite}
@keyframes p{0%,100%{opacity:1}50%{opacity:.3}}
@media (prefers-reduced-motion: reduce){.pulse{animation:none}}
.steps{display:flex;list-style:none;padding:0;margin:0 0 14px;gap:6px}
.steps li{flex:1;display:flex;align-items:center;gap:6px;justify-content:center;font-size:13px;color:var(--muted);
border:1px solid var(--line);border-radius:10px;padding:6px 4px;background:var(--card)}
.steps .dot{width:8px;height:8px;border-radius:50%;background:var(--line)}
.steps li.done{color:var(--text)}.steps li.done .dot{background:var(--accent)}
.steps li.now{border-color:var(--accent);background:var(--accent-soft);color:var(--text);font-weight:600}
.steps li.now .dot{background:var(--accent)}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:14px 16px;margin:0 0 12px}
.ev-title{font-size:17px;font-weight:700;margin:0}
.outcome{margin-top:8px;font-weight:600;color:var(--accent)}
.approval{border-color:var(--clay);background:var(--clay-soft)}
.approval.approved{border-color:var(--line);background:var(--card)}
.approval.rejected{border-color:var(--line);background:var(--card)}
.appr-head{display:flex;justify-content:space-between;align-items:flex-start;gap:8px;flex-wrap:wrap}
.appr-head h2{color:var(--text)}
pre{white-space:pre-wrap;word-break:break-word;font:13px/1.55 ui-monospace,SFMono-Regular,Consolas,monospace;
background:var(--code);border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin:6px 0}
.badge{font-size:12px;border-radius:999px;padding:2px 10px;border:1px solid currentColor;white-space:nowrap}
.badge.wait{color:var(--clay)}.badge.ok{color:var(--ok)}.badge.no{color:var(--no);white-space:normal}
.todos,.activity,.history{list-style:none;padding:0;margin:0}
.todos li{display:flex;gap:8px;padding:3px 0}.todos .mark{width:16px;flex:none;color:var(--muted)}
.todos li.completed{color:var(--muted)}.todos li.completed .mark{color:var(--ok)}
.todos li.in_progress .mark{color:var(--clay)}
.activity li,.history li{font-size:13px;padding:2px 0;border-bottom:1px dashed var(--line)}
.activity li:last-child,.history li:last-child{border-bottom:0}
.quote{border-left:3px solid var(--accent);padding:2px 0 2px 10px}
.answers{list-style:none;padding:0;margin:8px 0 0}
.answers li{padding:10px 0;border-top:1px solid var(--line)}
.ans-head{display:flex;align-items:center;gap:8px}
.ord{width:22px;height:22px;border-radius:50%;background:var(--accent-soft);color:var(--accent);font-size:12px;
display:grid;place-items:center;font-weight:700;flex:none}
.sec{margin-left:auto;font-variant-numeric:tabular-nums;color:var(--muted);font-size:13px}
.waiting{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:13px;margin-top:8px}
.status{font-size:13px;background:var(--accent-soft);border-radius:8px;padding:4px 10px;margin-top:8px}
.warn{color:var(--warn);font-size:13px}
.synthesis{border-color:var(--accent)}
.syn{margin:8px 0}.syn ul{margin:2px 0;padding-left:18px}
.big{font-size:16px}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.chip{font-size:12px;border:1px solid var(--line);border-radius:999px;padding:2px 10px}
.chip.adopted{border-color:var(--ok);color:var(--ok)}.chip.partial{border-color:var(--clay);color:var(--clay)}
.tablewrap{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line)}
th,td:first-child{white-space:nowrap}
th{color:var(--muted);font-weight:600}
footer{text-align:center;margin-top:18px}
@media (min-width:1200px){main{max-width:1880px;padding:16px 24px 24px}body{font-size:16px}
.cols{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;align-items:start}
pre,table,.small,.activity li,.history li,h2,h3{font-size:14px}
th,td{padding:5px 4px}th{white-space:normal}.tablewrap{overflow-x:visible}}
"""
