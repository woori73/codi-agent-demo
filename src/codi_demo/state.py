"""Small JSON state store: what the agent already saw, proposed, did or was told to hold.

`get_previous_state` reads it so the agent can stay silent on duplicates and resolved items.
The event replay also records world changes here (regrades, exam date changes).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EMPTY: dict[str, Any] = {"processed_sheets": {}, "proposals": [], "regrades": [], "exam_overrides": {},
                         "messages": [], "decisions": [], "panels": [], "assistant_stats": []}

ACTIVE = ("proposed", "scheduled", "held")


class StateStore:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.data: dict[str, Any] = json.loads(json.dumps(EMPTY))
        if self.path and self.path.is_file():
            self.data.update(json.loads(self.path.read_text(encoding="utf-8")))

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")

    def reset(self) -> None:
        self.data = json.loads(json.dumps(EMPTY))
        self.save()

    # --- sheets ----------------------------------------------------------------------
    def is_processed(self, sheet_hash: str) -> bool:
        return sheet_hash in self.data["processed_sheets"]

    def mark_processed(self, sheet_hash: str, file: str, student: str, at: str) -> None:
        self.data["processed_sheets"].setdefault(sheet_hash, {"file": file, "student": student, "at": at})
        self.save()

    # --- proposals -------------------------------------------------------------------
    def proposal(self, pid: str) -> dict[str, Any]:
        for p in self.data["proposals"]:
            if p["id"] == pid:
                return p
        raise KeyError(f"unknown proposal id: {pid}")

    def add_proposal(self, **fields: Any) -> dict[str, Any]:
        p = {"id": f"P-{len(self.data['proposals']) + 1}", "status": "proposed", "calendar_events": [],
             "hold_reason": "", "log": [], **fields}
        self.data["proposals"].append(p)
        self.save()
        return p

    def update_proposal(self, pid: str, note: str, **fields: Any) -> dict[str, Any]:
        p = self.proposal(pid)
        p.update(fields)
        p["log"].append(note)
        self.save()
        return p

    def add_calendar_event(self, pid: str, title: str, start: str, end: str) -> dict[str, Any]:
        p = self.proposal(pid)
        n = sum(len(x["calendar_events"]) for x in self.data["proposals"]) + 1
        ev = {"event_id": f"E-{n}", "title": title, "start": start, "end": end, "status": "on_phone"}
        p["calendar_events"].append(ev)
        p["status"] = "scheduled"
        p["log"].append(f"calendar {ev['event_id']} {start}")
        self.save()
        return ev

    def find_event(self, event_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
        for p in self.data["proposals"]:
            for ev in p["calendar_events"]:
                if ev["event_id"] == event_id:
                    return p, ev
        raise KeyError(f"unknown calendar event id: {event_id}")

    def hold(self, pid: str, tool: str, reason: str) -> None:
        p = self.proposal(pid)
        if tool == "add_calendar_event" and p["status"] == "proposed":
            p["status"] = "held"
            p["hold_reason"] = reason
        p["log"].append(f"rejected {tool}: {reason}")
        self.save()

    def scheduled_sessions(self) -> list[dict[str, Any]]:
        return [{**ev, "proposal_id": p["id"], "student": p["student"]}
                for p in self.data["proposals"] for ev in p["calendar_events"] if ev["status"] == "on_phone"]

    # --- world changes ---------------------------------------------------------------
    def add_regrade(self, file: str, no: int, now_correct: bool, note: str, at: str) -> None:
        self.data["regrades"].append({"file": file, "no": no, "now_correct": now_correct, "note": note, "at": at})
        self.save()

    def set_exam(self, subject: str, new_date: str, note: str, at: str) -> None:
        self.data["exam_overrides"][subject] = {"date": new_date, "note": note, "at": at}
        self.save()

    def log_decision(self, entry: dict[str, Any]) -> None:
        self.data["decisions"].append(entry)
        self.save()

    # --- asking assistants ---------------------------------------------------------------
    def add_panel(self, **fields: Any) -> dict[str, Any]:
        p = {"id": f"Q-{len(self.data['panels']) + 1}", "decision": None, **fields}
        self.data["panels"].append(p)
        self.save()
        return p

    def panel(self, pid: str) -> dict[str, Any]:
        for p in self.data["panels"]:
            if p["id"] == pid:
                return p
        raise KeyError(f"unknown panel id: {pid}")

    def record_panel_decision(self, pid: str, choice: str | None, reason: str, at: str) -> list[dict[str, Any]]:
        """Teacher's decision on a panel, and per-assistant stats (seconds, answered,
        adopted/partial/not, category). choice=None means the teacher rejected all options."""
        from .assistants.panel import adoption

        p = self.panel(pid)
        if p["decision"] is not None:
            raise ValueError(f"panel {pid} was already decided")
        p["decision"] = {"decision": "adopt" if choice else "rejected", "choice": choice or "", "reason": reason,
                         "at": at}
        answered = {a["id"]: a for a in p.get("answers", [])}
        rows = []
        for aid, label in zip(p.get("sent_to", []), p.get("sent_to_labels", [])):
            a = answered.get(aid)
            stance = p.get("stances", {}).get(aid, "") if a else ""
            rows.append({"panel_id": pid, "assistant": aid, "label": label, "category": p.get("category", ""),
                         "seconds": a["seconds"] if a else None, "answered": a is not None, "stance": stance,
                         "adoption": adoption(stance, choice) if a else "not", "at": at})
        self.data["assistant_stats"].extend(rows)
        p["decision"]["stats"] = rows
        self.save()
        return rows

    def assistant_stats_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for r in self.data["assistant_stats"]:
            s = out.setdefault(r["assistant"], {"label": r["label"], "asked": 0, "answered": 0, "adopted": 0,
                                                "partial": 0, "not": 0, "avg_seconds": None, "_secs": []})
            s["asked"] += 1
            s["answered"] += int(r["answered"])
            s[r["adoption"]] += 1
            if r["seconds"] is not None:
                s["_secs"].append(r["seconds"])
        for s in out.values():
            secs = s.pop("_secs")
            s["avg_seconds"] = round(sum(secs) / len(secs), 1) if secs else None
        return out

    def view(self, student: str = "") -> dict[str, Any]:
        """What the agent already did, filtered to one student if given."""
        props = [p for p in self.data["proposals"] if not student or p["student"] == student]
        sheets = [{"hash": h, **v} for h, v in self.data["processed_sheets"].items()
                  if not student or v["student"] == student]
        return {"processed_sheets": sheets, "proposals": props,
                "messages_prepared": [m for m in self.data["messages"] if not student or m["student"] == student],
                "regrades": self.data["regrades"], "exam_overrides": self.data["exam_overrides"],
                "recent_decisions": [d for d in self.data["decisions"] if not student or d.get("student") == student][-10:],
                "assistant_panels": [{k: p.get(k) for k in ("id", "student", "category", "question", "decision")}
                                     for p in self.data["panels"] if not student or p.get("student") == student],
                "assistant_stats": self.assistant_stats_summary()}
