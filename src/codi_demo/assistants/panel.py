"""Ask several assistants one question and show the answers in arrival order.

Timeline (printed as it happens and written to out/<case>/assistants.md + .json):
- each answer as it arrives: 「1. <비서> — 12초」 + a short answer, and the ones still waiting on one line
- at 60 s: one status line only
- at the 3-minute cap: stop waiting, the missing ones are listed
- then, and only then, the 종합의견 (결론 -> 공통 -> 차이 -> 추천 -> 근거)
The decision (adopt / reject) is asked afterwards by the agent (decide_opinion, approval-gated).
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends import ApiClaudeBackend, ScriptedAssistant
from .base import (
    DEFAULT_CONFIG,
    AssistantBackend,
    AssistantDispatchError,
    AssistantsConfig,
    AssistantSpec,
    Clock,
    RealClock,
    VirtualClock,
    load_config,
)
from .fake_phone import FakeApp, FakeAssistantPhone
from .howto import HowtoMemory, timing_rows, timing_table_md
from .phone_app import AdbAssistantPhone, PhoneAppBackend
from .synth import RuleSynthesizer, Synthesizer

STATUS_AT_S = 60.0
CAP_S = 180.0
POLL_INTERVAL_S = 3.0
DEFAULT_FAKE_ANSWER = "(가짜 답) A안이 무난합니다. 다만 학생 반응을 보고 B안도 고려하세요."


def short(text: str, n: int = 120) -> str:
    one = " ".join(text.split())
    return one if len(one) <= n else one[: n - 1] + "…"


@dataclass
class PanelResult:
    question: str
    answers: list[dict[str, Any]] = field(default_factory=list)  # arrival order
    timed_out: list[dict[str, Any]] = field(default_factory=list)
    failed: list[dict[str, Any]] = field(default_factory=list)
    dispatch: list[dict[str, Any]] = field(default_factory=list)
    status_line: str | None = None
    capped: bool = False
    total_seconds: float = 0.0
    lines: list[str] = field(default_factory=list)


def run_panel(backends: list[AssistantBackend], question: str, clock: Clock, emit: Callable[[str], None] = print,
              poll_interval: float = POLL_INTERVAL_S, status_at: float = STATUS_AT_S, cap: float = CAP_S,
              time_note: str = "", on_update: Callable[[PanelResult, list[str]], None] | None = None) -> PanelResult:
    """Dispatch to every backend (API ones first: they run in parallel; phone apps one after
    another without waiting for replies), then poll in turn until all answered or `cap`.
    `on_update(result, waiting_labels)` is called after every printed line (live panel)."""
    res = PanelResult(question)
    pending: list[AssistantBackend] = []

    def say(line: str) -> None:
        res.lines.append(line)
        emit(line)
        if on_update is not None:
            on_update(res, [p.label for p in pending])

    t0 = clock.now()
    say(f"질문을 보냅니다 ({len(backends)}곳){time_note}")
    ordered = sorted(backends, key=lambda b: isinstance(b, PhoneAppBackend))
    for b in ordered:
        try:
            b.dispatch(question)
        except (AssistantDispatchError, RuntimeError, ValueError) as exc:
            res.failed.append({"id": b.id, "label": b.label, "error": str(exc)})
            say(f"  x {b.label}: 보내지 못함 — {exc}")
            continue
        t = b.timing or {}
        res.dispatch.append({"id": b.id, "label": b.label, **t})
        how = {"memory": "익힌 방법", "discovery": "화면 보고 찾음", "fallback": "익힌 위치 실패 → 다시 찾음"}.get(
            t.get("mode", ""), t.get("mode", ""))
        say(f"  -> {b.label} 보냄" + (f" ({how}, {t.get('dispatch_s', 0):.0f}초)" if isinstance(b, PhoneAppBackend) else ""))
        pending.append(b)

    while pending:
        arrived = []
        for b in list(pending):
            reply = b.poll()
            if reply is not None:
                at = reply.at if reply.at is not None else clock.now()
                arrived.append((at, b, reply))
                pending.remove(b)
        for at, b, reply in sorted(arrived, key=lambda x: x[0]):
            ans = {"order": len(res.answers) + 1, "id": b.id, "label": b.label, "backend": b.spec.backend,
                   "seconds": round(at - t0), "response_seconds": round(at - (b.dispatched_at or t0), 1),
                   "text": reply.text}
            res.answers.append(ans)
            say(f"{ans['order']}. {b.label} — {ans['seconds']}초")
            say(f"   {short(reply.text)}")
            if pending:
                say(f"   대기 중: {', '.join(p.label for p in pending)}")
        elapsed = clock.now() - t0
        if pending and res.status_line is None and elapsed >= status_at:
            res.status_line = (f"[{int(status_at)}초] {len(res.answers)}/{len(res.answers) + len(pending)} 도착 · "
                               f"대기 중: {', '.join(p.label for p in pending)}")
            say(res.status_line)
        if not pending:
            break
        if elapsed >= cap:
            res.capped = True
            res.timed_out = [{"id": p.id, "label": p.label} for p in pending]
            say(f"[{int(cap)}초] 시간 제한: {', '.join(p.label for p in pending)} 응답 없음 → 받은 답으로 종합합니다")
            break
        clock.sleep(poll_interval)
    for b in backends:
        b.close()
    res.total_seconds = round(clock.now() - t0, 1)
    return res


def adoption(stance: str, choice: str | None) -> str:
    """adopted / partial / not, for one assistant's stance against the teacher's choice."""
    if not choice or not stance:
        return "not"
    if stance == choice:
        return "adopted"
    if stance == "mixed" or choice == "mixed":
        return "partial"
    return "not"


# --- runtime -----------------------------------------------------------------------------

@dataclass
class PanelRuntime:
    config: AssistantsConfig
    clock: Clock
    make_backend: Callable[[AssistantSpec], AssistantBackend]
    synthesizer: Synthesizer
    memory: HowtoMemory
    device: Callable[[], str] = lambda: ""
    emit: Callable[[str], None] = print
    virtual_time: bool = False
    poll_interval: float = POLL_INTERVAL_S
    status_at: float = STATUS_AT_S
    cap: float = CAP_S
    label: str = ""
    observer: Callable[[str, dict[str, Any]], None] | None = None  # live panel: ("progress"|"record", data)


def fake_apps(config: AssistantsConfig) -> dict[str, FakeApp]:
    apps = {}
    for spec in config.assistants:
        if spec.backend != "phone_app":
            continue
        f = config.fake.get(spec.id, {})
        apps[spec.package] = FakeApp(spec.package, f.get("answer", DEFAULT_FAKE_ANSWER), f.get("delay_s", 30),
                                     loading_dumps=int(f.get("loading_dumps", 1)),
                                     accepts_send_text=bool(f.get("accepts_send_text", True)))
    return apps


def build_runtime(config_path: str | Path | None = None, *, fake_answers: bool = True, fake_phone: bool = True,
                  adb_driver: Any = None, memory_path: str | Path | None = None, synth_model: Any = None,
                  emit: Callable[[str], None] = print, config: AssistantsConfig | None = None) -> PanelRuntime:
    """fake_answers: API assistants answer from the script (no key). fake_phone: phone apps run on
    the simulated phone (virtual time when both are fake). Otherwise real Claude / real adb phone."""
    config = config or load_config(config_path or DEFAULT_CONFIG)
    virtual = fake_answers and fake_phone
    clock: Clock = VirtualClock() if virtual else RealClock()
    memory = HowtoMemory(memory_path)
    phone: Any
    if fake_phone:
        phone = FakeAssistantPhone(clock, fake_apps(config))
    else:
        phone = AdbAssistantPhone(adb_driver, config.allowed_packages()) if adb_driver is not None else None

    def make_backend(spec: AssistantSpec) -> AssistantBackend:
        if spec.backend == "phone_app":
            if phone is None:
                raise AssistantDispatchError("no phone backend configured")
            return PhoneAppBackend(spec, phone, memory, clock)
        if spec.backend == "fake" or fake_answers:
            f = config.fake.get(spec.id, {})
            return ScriptedAssistant(spec, clock, f.get("answer", DEFAULT_FAKE_ANSWER), f.get("delay_s", 10))
        return ApiClaudeBackend(spec, clock)

    if fake_answers or synth_model is None:
        synthesizer: Synthesizer = RuleSynthesizer()
    else:
        from .synth import ModelSynthesizer
        synthesizer = ModelSynthesizer(synth_model)
    d = config.defaults
    return PanelRuntime(config, clock, make_backend, synthesizer, memory,
                        device=(phone.device_id if phone is not None else (lambda: "")), emit=emit,
                        virtual_time=virtual, poll_interval=float(d.get("poll_interval_s", POLL_INTERVAL_S)),
                        status_at=float(d.get("status_at_s", STATUS_AT_S)), cap=float(d.get("cap_s", CAP_S)),
                        label=" + ".join(config.sources))


# --- outputs ------------------------------------------------------------------------------

def panel_paths(out_dir: Path, panel_id: str) -> tuple[Path, Path]:
    stem = "assistants" if panel_id in ("", "Q-1") else f"assistants_{panel_id}"
    return out_dir / f"{stem}.md", out_dir / f"{stem}.json"


def render_md(record: dict[str, Any]) -> str:
    syn = record.get("synthesis") or {}
    lines = [f"# 비서들에게 물어보기 — {record['panel_id']}", "",
             f"- 질문 (보낸 문장 그대로): {record['question']}",
             f"- 받은 비서: {', '.join(record['sent_to_labels'])}",
             f"- 시간: {'가상 시간 (가짜 실행: 스크립트 답·가상 휴대폰)' if record['virtual_time'] else '실제 시간'}"
             f" · 전체 {record['total_seconds']}초", "", "## 도착 순서"]
    for a in record["answers"]:
        lines += [f"{a['order']}. {a['label']} — {a['seconds']}초", f"   > {short(a['text'], 300)}"]
    if record.get("status_line"):
        lines.append(f"- {record['status_line']}")
    for t in record.get("timed_out", []):
        lines.append(f"- 시간 초과 (3분): {t['label']}")
    for f in record.get("failed", []):
        lines.append(f"- 보내지 못함: {f['label']} — {f['error']}")
    lines += ["", f"## 종합의견 ({syn.get('method', '')})"]
    for key, title in (("conclusion", "결론"), ("common", "공통"), ("differences", "차이"),
                       ("recommendation", "추천"), ("evidence", "근거")):
        val = syn.get(key, "")
        lines += ["", f"### {title}"] + ([f"- {v}" for v in val] if isinstance(val, list) else [str(val)])
    lines += ["", "## 보내기에 걸린 시간 (이번 실행)", "| 비서 | 방법 | 보내기(초) | 답 찾기 |", "|---|---|---|---|"]
    for d in record.get("dispatch", []):
        lines.append(f"| {d['label']} | {d.get('mode', '')} | {d.get('dispatch_s', 0)} | {d.get('reply_detect') or '-'} |")
    dec = record.get("decision")
    lines += ["", "## 선생님 결정"]
    if dec:
        lines += [f"- 결정: {dec['decision']}" + (f" — 선택 {dec['choice']}" if dec.get("choice") else ""),
                  f"- 사유: {dec.get('reason') or '-'}",
                  "- 비서별 반영: " + ", ".join(f"{s['label']}={s['adoption']}" for s in dec.get("stats", []))]
    else:
        lines.append("- 결정 대기")
    return "\n".join(lines) + "\n"


def write_record(out_dir: Path, record: dict[str, Any]) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    md, js = panel_paths(out_dir, record["panel_id"])
    md.write_text(render_md(record), encoding="utf-8")
    js.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"md": str(md), "json": str(js)}


def read_record(out_dir: Path, panel_id: str) -> dict[str, Any] | None:
    _, js = panel_paths(out_dir, panel_id)
    return json.loads(js.read_text(encoding="utf-8")) if js.is_file() else None


def annotate_langsmith(metadata: dict[str, Any]) -> bool:
    """Attach timings to the current LangSmith run, if tracing is on. Never fails the run."""
    try:
        from langsmith.run_helpers import get_current_run_tree

        rt = get_current_run_tree()
        if rt is None:
            return False
        rt.add_metadata(metadata)
        return True
    except Exception:
        return False


def compose_outgoing(question: str, options: dict[str, str], context: str) -> str:
    """The text that actually goes to each assistant: the question, the context and every option,
    exactly as shown on the approval card (otherwise assistants answer "A/B 내용이 없다")."""
    parts = [question.strip()]
    if context.strip():
        parts.append(f"맥락: {context.strip()}")
    for key, text in (options or {}).items():
        parts.append(f"{key}안: {text}")
    return "\n".join(parts)


def _ask(runtime: PanelRuntime, panel_id: str, question: str, specs: list[AssistantSpec], options: dict[str, str],
         context: str, out_dir: Path) -> dict[str, Any]:
    backends = [runtime.make_backend(s) for s in specs]
    note = " · 가상 시간(가짜 실행)" if runtime.virtual_time else ""
    observer = runtime.observer
    on_update = None
    if observer is not None:
        def on_update(r: PanelResult, waiting: list[str]) -> None:
            observer("progress", {"panel_id": panel_id, "question": question, "answers": list(r.answers),
                                  "waiting": waiting, "status_line": r.status_line, "failed": list(r.failed),
                                  "timed_out": list(r.timed_out), "virtual_time": runtime.virtual_time})
    res = run_panel(backends, compose_outgoing(question, options, context), runtime.clock, runtime.emit,
                    runtime.poll_interval, runtime.status_at,
                    runtime.cap, time_note=note, on_update=on_update)
    reply_detect = {b.id: b.timing.get("reply_detect") for b in backends}
    for d in res.dispatch:
        d["reply_detect"] = reply_detect.get(d["id"])
    # synthesis only now: every assistant answered, or the cap was reached
    synthesis = runtime.synthesizer.synthesize(question, options, res.answers, context)
    runtime.emit("")
    runtime.emit(f"[종합의견] 결론: {synthesis.get('conclusion', '')}")
    for key, title in (("common", "공통"), ("differences", "차이")):
        for v in synthesis.get(key) or []:
            runtime.emit(f"  {title}: {v}")
    runtime.emit(f"  추천: {synthesis.get('recommendation', '')}")
    for v in synthesis.get("evidence") or []:
        runtime.emit(f"  근거: {v}")
    device = ""
    try:
        device = runtime.device()
    except Exception:
        device = ""
    phone_specs = [(s.id, s.label) for s in specs if s.backend == "phone_app"]
    rows = timing_rows(runtime.memory, device, phone_specs) if device else []
    record = {"panel_id": panel_id, "question": question, "options": options, "context": context,
              "sent_to": [s.id for s in specs], "sent_to_labels": [s.label for s in specs],
              "virtual_time": runtime.virtual_time, "answers": res.answers, "status_line": res.status_line,
              "timed_out": res.timed_out, "failed": res.failed, "capped": res.capped,
              "total_seconds": res.total_seconds, "dispatch": res.dispatch, "synthesis": synthesis,
              "timeline": res.lines, "howto_timing": rows, "config_sources": runtime.config.sources,
              "decision": None}
    files = write_record(out_dir, record)
    if rows:
        table = out_dir / "howto_timing.md"
        table.write_text(timing_table_md(rows, runtime.virtual_time), encoding="utf-8")
        files["timing"] = str(table)
    record["files"] = files
    if observer is not None:
        observer("record", record)
    annotate_langsmith({"codi_panel_id": panel_id, "codi_panel_total_s": res.total_seconds,
                        "codi_dispatch": res.dispatch, "codi_howto_timing": rows,
                        "codi_virtual_time": runtime.virtual_time,
                        "codi_arrival_order": [(a["label"], a["seconds"]) for a in res.answers]})
    return record


try:  # a child run in LangSmith (no-op without tracing env vars)
    from langsmith import traceable

    ask_panel = traceable(
        name="codi-ask-assistants", run_type="chain",
        process_inputs=lambda i: {k: i.get(k) for k in ("panel_id", "question", "options")},
        process_outputs=lambda o: {k: (o or {}).get(k) for k in ("answers", "synthesis", "dispatch", "howto_timing")}
        if isinstance(o, dict) else {},
    )(_ask)
except Exception:  # pragma: no cover
    ask_panel = _ask
