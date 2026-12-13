"""Tools given to the Deep Agent. Phone writes are gated by `interrupt_on` in agent.py.

There is deliberately no tool that sends a message and none that deletes without approval.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from .data import KST, REPO_ROOT, Workspace
from .phone import PhoneDriver, require_fake_number
from .redact import ScreenRedactor, mask_numbers
from .state import ACTIVE, StateStore
from .trace import RunTrace

READ_TOOLS = ("read_graded_sheet", "get_learning_history", "get_previous_state", "read_calendar",
              "read_phone_screen")
APPROVAL_TOOLS = ("add_calendar_event", "remove_calendar_event", "prepare_message", "ask_assistants",
                  "decide_opinion")
# decide_opinion: the teacher may approve the recommended option, pick another (edit) or reject all
EDITABLE_APPROVAL_TOOLS = ("decide_opinion",)
ACTIONS = ("propose", "no_action", "light_note", "withdraw", "reslot", "keep", "adopt", "decline")
_PARTICLE = {"가": "이", "는": "은", "를": "을", "와": "과"}


def parse_local_datetime(value: str) -> datetime:
    """Parse 'YYYY-MM-DDTHH:MM' (academy local time, KST) or an ISO string with an offset."""
    dt = datetime.fromisoformat(value.strip().replace(" ", "T"))
    return dt if dt.tzinfo else dt.replace(tzinfo=KST)


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _in_range(stamp: str, date_from: str, date_to: str) -> bool:
    return date_from <= stamp[:10] <= date_to


def _display_path(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


@dataclass
class DemoContext:
    workspace: Workspace
    phone: PhoneDriver
    trace: RunTrace
    state: StateStore = field(default_factory=StateStore)
    out_dir: Path = field(default_factory=lambda: REPO_ROOT / "out")
    now: str = ""  # time of the event being handled, 'YYYY-MM-DDTHH:MM'
    redactor: ScreenRedactor = field(default_factory=ScreenRedactor)
    assistants: Any = None  # assistants.PanelRuntime; None = scripted fake runtime (virtual time)

    def assistant_runtime(self) -> Any:
        if self.assistants is None:
            from .assistants import build_runtime

            self.assistants = build_runtime(fake_answers=True, fake_phone=True)
        return self.assistants


def prepare_question(ws: Workspace, text: str) -> str:
    """The exact text that leaves the machine: student labels become 「이 학생」 (particle fixed),
    phone-number-like and long digit strings are masked."""
    labels = sorted({s["label"] for s in ws.students["students"]}, key=len, reverse=True)
    for label in labels:
        text = re.sub(re.escape(label) + r"(\s*학부모)?(가|는|를|와|이|은|을|과|의)?",
                      lambda m: ("이 학생" + (" 학부모" if m.group(1) else "")
                                 + _PARTICLE.get(m.group(2) or "", m.group(2) or "")), text)
    return mask_numbers(text.strip())


def apply_panel_decision(ctx: "DemoContext", panel_id: str, choice: str | None, reason: str) -> list[dict[str, Any]]:
    """Store the teacher's decision on a panel (per-assistant stats) and update out/assistants.*."""
    from .assistants.panel import read_record, write_record

    rows = ctx.state.record_panel_decision(panel_id, choice, reason, ctx.now)
    record = read_record(ctx.out_dir, panel_id)
    if record is not None:
        record["decision"] = ctx.state.panel(panel_id)["decision"]
        write_record(ctx.out_dir, record)
    ctx.trace.record_panel("panel_decision", panel_id=panel_id, choice=choice or "", reason=reason,
                           adoption={r["label"]: r["adoption"] for r in rows})
    return rows


def build_tools(ctx: DemoContext) -> list[BaseTool]:
    ws, st = ctx.workspace, ctx.state

    def run(name: str, args: dict[str, Any], fn) -> str:
        try:
            result = fn()
            ctx.trace.record_tool_call(name, args, result, ok=not (isinstance(result, dict) and result.get("error")))
        except Exception as exc:  # report every failure to the model and the log instead of crashing
            result = {"error": f"{type(exc).__name__}: {exc}"}
            ctx.trace.record_tool_call(name, args, result, ok=False)
        return _dump(result)

    # --- read tools -----------------------------------------------------------------
    def read_graded_sheet(file: str) -> str:
        """Read a graded test sheet (student, subject, date, items with concept, right/wrong and
        wrong-answer type). `content_hash` identifies the file contents (compare it with
        get_previous_state to spot a duplicate). Regrade corrections already received are applied
        and listed under `corrections`."""
        def _read():
            sheet, digest = ws.sheet(file)
            fixes = [r for r in st.data["regrades"] if Path(r["file"]).name == Path(file).name]
            items = []
            for it in sheet["items"]:
                fix = next((r for r in fixes if r["no"] == it["no"]), None)
                if fix and fix["now_correct"]:
                    it = {"no": it["no"], "concept": it["concept"], "correct": True,
                          "regraded": f"채점 정정 ({fix['at']}): {fix['note']}"}
                items.append(it)
            return {"file": file, "content_hash": digest, "sheet_id": sheet["sheet_id"], "student": sheet["student"],
                    "subject": sheet["subject"], "test": sheet["test"], "date": sheet["date"], "items": items,
                    "corrections": fixes}
        return run("read_graded_sheet", {"file": file}, _read)

    def get_learning_history(student: str) -> str:
        """Past wrong answers of a student by concept: how often, which explanation styles were
        already tried and with what result, and whether the concept was resolved."""
        return run("get_learning_history", {"student": student}, lambda: ws.learning_history(student))

    def get_previous_state(student: str = "") -> str:
        """What this agent already handled: processed sheet hashes, proposals (status proposed /
        scheduled / held with the owner's hold reason / withdrawn), calendar events it added,
        prepared messages, regrades and exam date changes. Empty student = everyone."""
        return run("get_previous_state", {"student": student}, lambda: st.view(student))

    def read_calendar(date_from: str, date_to: str) -> str:
        """The teacher's busy blocks, free study-room slots, review sessions this agent already
        put on the calendar, and school exam dates (with announced changes), for dates
        YYYY-MM-DD..YYYY-MM-DD. Source: the demo data file, not the phone's real calendar."""
        def _read():
            cal = ws.calendar
            exams = []
            for ex in cal["exams"]:
                ov = st.data["exam_overrides"].get(ex["subject"])
                exams.append({**ex, "date": ov["date"], "changed_from": ex["date"], "change_note": ov["note"]}
                             if ov else ex)
            return {
                "source": "data/calendar.json (가상 데이터)",
                "owner_busy": [b for b in cal["owner_busy"] if _in_range(b["start"], date_from, date_to)],
                "session_slots": [s for s in cal["session_slots"] if _in_range(s["start"], date_from, date_to)],
                "codi_sessions": [s for s in st.scheduled_sessions() if _in_range(s["start"], date_from, date_to)],
                "exams": exams,
            }
        return run("read_calendar", {"date_from": date_from, "date_to": date_to}, _read)

    def read_phone_screen() -> str:
        """Read the visible text of the phone's current screen. Use it to verify an action.
        For privacy only text that our own actions put on screen (plus common UI labels) is
        returned; other text is dropped and phone-number-like digits are masked.
        If the result is empty the app may still be loading: read again (up to 3 times)."""
        def _read():
            ctx.phone.ensure_safe_device()
            raw = ctx.phone.read_screen()
            texts, dropped = ctx.redactor.redact(raw)
            out: dict[str, Any] = {"visible_text": texts, "empty": not raw, "redacted_items": dropped}
            if not raw:
                out["hint"] = "화면 텍스트가 비어 있습니다. 앱이 아직 열리는 중일 수 있으니 다시 읽어 보세요."
            return out
        return run("read_phone_screen", {}, _read)

    # --- local outputs (no external effect) -----------------------------------------
    def write_review_plan(student: str, kind: str, markdown: str) -> str:
        """Save a document for the teacher under out/: kind 'plan' (review plan + worksheet),
        'withdrawal' (why a proposal was withdrawn) or 'note'. Local file only, nothing is sent."""
        def _write():
            if kind not in ("plan", "withdrawal", "note"):
                return {"error": "kind must be plan, withdrawal or note"}
            ctx.out_dir.mkdir(parents=True, exist_ok=True)
            n = len(list(ctx.out_dir.glob("*.md"))) + 1
            path = ctx.out_dir / f"{n:02d}_{student}_{kind}.md"
            path.write_text(f"<!-- Codi demo · 가상 데이터 · {ctx.now} -->\n{markdown.strip()}\n", encoding="utf-8")
            return {"saved": True, "path": _display_path(path)}
        return run("write_review_plan", {"student": student, "kind": kind, "chars": len(markdown)}, _write)

    def record_decision(student: str, action: str, reason: str, evidence: list[str] | None = None,
                        sheet_file: str = "", concepts: list[str] | None = None,
                        problem_ids: list[int] | None = None, method: str = "", plan_file: str = "",
                        proposal_id: str = "") -> str:
        """Record your judgment for this event BEFORE any phone action, also when you decide to do
        nothing. action: propose (new review proposal; returns proposal_id), no_action (silent),
        light_note, withdraw (cancel a proposal), reslot (move a session), keep.
        Give sheet_file when the decision is about a sheet so it is marked as handled."""
        args = {"student": student, "action": action, "reason": reason, "evidence": evidence or [],
                "sheet_file": sheet_file, "concepts": concepts or [], "problem_ids": problem_ids or [],
                "method": method, "plan_file": plan_file, "proposal_id": proposal_id}

        def _record():
            if action not in ACTIONS:
                return {"error": f"action must be one of {', '.join(ACTIONS)}"}
            out: dict[str, Any] = {"recorded": True}
            subject = ""
            if sheet_file:
                sheet, digest = ws.sheet(sheet_file)
                subject = sheet["subject"]
                st.mark_processed(digest, sheet_file, student, ctx.now)
            if action == "propose":
                if not sheet_file:
                    return {"error": "propose needs sheet_file"}
                p = st.add_proposal(student=student, subject=subject, sheet_file=sheet_file, concepts=concepts or [],
                                    problem_ids=problem_ids or [], method=method, plan_file=plan_file,
                                    reason=reason, created_at=ctx.now)
                out["proposal_id"] = p["id"]
            elif proposal_id:
                status = {"withdraw": "withdrawn"}.get(action)
                p = st.update_proposal(proposal_id, f"{action}: {reason}", **({"status": status} if status else {}))
                out["proposal_status"] = p["status"]
            st.log_decision({"at": ctx.now, "student": student, "action": action, "reason": reason,
                             **({"proposal_id": out.get("proposal_id") or proposal_id})})
            ctx.trace.record_decision(student, action, reason, evidence or [], out.get("proposal_id") or proposal_id)
            return out
        return run("record_decision", args, _record)

    # --- phone writes (approval required, see agent.py interrupt_on) -----------------
    def add_calendar_event(proposal_id: str, title: str, start: str, end: str, note: str) -> str:
        """Put a review session for a proposal on the phone's demo Calendar. start/end are local
        time 'YYYY-MM-DDTHH:MM'. Requires the teacher's approval (the run pauses for it)."""
        args = {"proposal_id": proposal_id, "title": title, "start": start, "end": end, "note": note}

        def _add():
            p = st.proposal(proposal_id)
            if p["status"] not in ACTIVE:
                return {"error": f"proposal {proposal_id} is {p['status']}; not adding"}
            begin, finish = parse_local_datetime(start), parse_local_datetime(end)
            if finish <= begin:
                return {"error": "end must be after start"}
            ctx.phone.ensure_safe_device()
            ctx.redactor.add_own(title, note)
            result = ctx.phone.add_calendar_event(title, begin, finish, note)
            if result.get("saved"):
                result["event_id"] = st.add_calendar_event(proposal_id, title, start, end)["event_id"]
            return result
        return run("add_calendar_event", args, _add)

    def remove_calendar_event(event_id: str, reason: str) -> str:
        """Remove a review session this agent added earlier (event_id from get_previous_state).
        Requires the teacher's approval. On a real phone deletion is left to the teacher."""
        args = {"event_id": event_id, "reason": reason}

        def _remove():
            p, ev = st.find_event(event_id)
            if ev["status"] != "on_phone":
                return {"error": f"event {event_id} is {ev['status']}"}
            ctx.phone.ensure_safe_device()
            ctx.redactor.add_own(f"일정 삭제됨: {ev['title']}")
            result = ctx.phone.remove_calendar_event(ev["title"], parse_local_datetime(ev["start"]))
            ev["status"] = "removed" if result.get("removed") else "removal_left_to_teacher"
            st.update_proposal(p["id"], f"remove {event_id}: {reason} -> {ev['status']}")
            return {**result, "event_id": event_id, "status": ev["status"]}
        return run("remove_calendar_event", args, _remove)

    def prepare_message(proposal_id: str, to_label: str, body: str) -> str:
        """Open the SMS composer prefilled for a parent label (e.g. '학생B 학부모') and STOP before
        sending. The teacher sends it personally. Requires the teacher's approval."""
        args = {"proposal_id": proposal_id, "to_label": to_label, "body": body}

        def _prepare():
            p = st.proposal(proposal_id)
            try:
                number = ws.parent_phone(to_label)
            except KeyError:
                return {"error": f"unknown parent label '{to_label}'; use parent_label from get_learning_history"}
            number = require_fake_number(number)  # refuses anything but 010-0000-XXXX
            ctx.phone.ensure_safe_device()
            ctx.redactor.add_own(body, to_label)
            result = ctx.phone.prepare_sms(number, body)
            st.data["messages"].append({"proposal_id": p["id"], "student": p["student"], "to_label": to_label,
                                        "at": ctx.now, "sent": False})
            st.save()
            return {**result, "to_label": to_label, "to_number_fake": number,
                    "note": "작성 화면만 열었고 보내기는 누르지 않았습니다. 발송은 선생님이 직접 합니다."}
        return run("prepare_message", args, _prepare)

    # --- asking several AI assistants (approval required) -----------------------------
    def ask_assistants(question: str, assistants: list[str] | None = None, options: dict[str, str] | None = None,
                       category: str = "", student: str = "", context: str = "") -> str:
        """Ask several personal AI assistants (Claude API and assistant apps on the phone) the same
        question and collect their answers in arrival order (status at 60 s, stop at 3 minutes),
        then a 종합의견 (결론→공통→차이→추천→근거). Requires the teacher's approval; nothing is
        sent before it. Only AI assistants receive it, never people. `assistants`: ids from the
        config (empty = all enabled). `options`: e.g. {"A": "...", "B": "..."}. `context`: short
        non-personal context (student labels are replaced by 「이 학생」 before sending).
        Returns panel_id, answers, synthesis and the recommended option."""
        args = {"question": question, "assistants": assistants or [], "options": options or {},
                "category": category, "student": student}

        def _ask():
            from .assistants import ask_panel

            rt = ctx.assistant_runtime()
            try:
                specs = rt.config.resolve(assistants)
            except KeyError as exc:
                return {"error": f"{exc}; known: {[a.id for a in rt.config.assistants]}"}
            if not specs:
                return {"error": "no assistant is enabled in the config"}
            q, extra = prepare_question(ws, question), prepare_question(ws, context)
            panel = st.add_panel(student=student, category=category, question=q, options=options or {},
                                 sent_to=[a.id for a in specs], sent_to_labels=[a.label for a in specs], at=ctx.now)
            rec = ask_panel(rt, panel["id"], q, specs, options or {}, extra, ctx.out_dir)
            syn = rec["synthesis"]
            panel.update(answers=[{"id": a["id"], "label": a["label"], "seconds": a["seconds"]} for a in rec["answers"]],
                         stances=syn.get("stances", {}), recommended=syn.get("recommended", ""),
                         timed_out=[t["id"] for t in rec["timed_out"]])
            st.save()
            ctx.trace.record_panel("assistants_panel", panel_id=panel["id"], question=q,
                                   arrival=[(a["label"], a["seconds"]) for a in rec["answers"]],
                                   status_line=rec["status_line"], timed_out=rec["timed_out"], failed=rec["failed"],
                                   dispatch=rec["dispatch"], howto_timing=rec["howto_timing"],
                                   virtual_time=rec["virtual_time"])
            return {"panel_id": panel["id"], "question_sent": q, "sent_to": rec["sent_to_labels"],
                    "answers": [{k: a[k] for k in ("order", "label", "seconds")} | {"text": a["text"][:400]}
                                for a in rec["answers"]],
                    "status_line": rec["status_line"], "timed_out": [t["label"] for t in rec["timed_out"]],
                    "failed": rec["failed"], "synthesis": syn, "recommended": syn.get("recommended", ""),
                    "options": options or {}, "files": rec["files"], "virtual_time": rec["virtual_time"]}
        return run("ask_assistants", args, _ask)

    def decide_opinion(panel_id: str, choice: str, options: dict[str, str] | None = None, reason: str = "") -> str:
        """Ask the teacher to decide after the 종합의견: put your recommended option in `choice`
        (an option key or 'mixed') and the options in `options`. The teacher approves it, picks
        another option, or rejects all. Records per-assistant stats (adopted / partial / not)."""
        args = {"panel_id": panel_id, "choice": choice, "options": options or {}, "reason": reason}

        def _decide():
            panel = st.panel(panel_id)
            valid = set(panel.get("options") or {}) | {"mixed"}
            if choice not in valid:
                return {"error": f"choice must be one of {sorted(valid)}"}
            rows = apply_panel_decision(ctx, panel_id, choice, reason)
            return {"decided": True, "choice": choice,
                    "adoption": {r["label"]: r["adoption"] for r in rows}}
        return run("decide_opinion", args, _decide)

    main = [read_graded_sheet, get_learning_history, get_previous_state, read_calendar, read_phone_screen,
            write_review_plan, record_decision, add_calendar_event, remove_calendar_event, prepare_message,
            ask_assistants, decide_opinion]
    return [StructuredTool.from_function(fn) for fn in main]


def build_writer_tools(ctx: DemoContext) -> list[BaseTool]:
    """Tools of the worksheet-writer subagent: it can only read the problem bank."""
    def get_problem_bank(concept: str) -> str:
        """Practice problems (id, text, answer) and explanation notes per style (그림/예시/단계별)
        for one concept."""
        result = ctx.workspace.problems(concept)
        ctx.trace.record_tool_call("get_problem_bank", {"concept": concept}, result, ok=True)
        return _dump(result)
    return [StructuredTool.from_function(get_problem_bank)]
