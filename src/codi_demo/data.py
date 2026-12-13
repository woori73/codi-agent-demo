"""Fake attendance data access (read-only)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any

DEFAULT_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "sample_attendance.json"

# Korea has no daylight saving time, so a fixed offset is exact and needs no tzdata on Windows.
KST = timezone(timedelta(hours=9), name="KST")


@dataclass(frozen=True)
class Dataset:
    raw: dict[str, Any]

    @classmethod
    def load(cls, path: str | Path = DEFAULT_DATA_PATH) -> "Dataset":
        with open(path, encoding="utf-8") as fh:
            return cls(json.load(fh))

    def _student(self, student_id: str) -> dict[str, Any]:
        for student in self.raw["students"]:
            if student["id"] == student_id:
                return student
        raise KeyError(f"unknown student id: {student_id}")

    def absences(self, date: str) -> dict[str, Any]:
        """Absent students on `date`, with the facts needed to judge a make-up class.

        Parent phone numbers are deliberately NOT returned: the model only sees a parent
        label; the number is resolved inside `prepare_message`.
        """
        records = self.raw["attendance"].get(date)
        if records is None:
            return {"date": date, "found": False, "absent": [], "present_count": 0,
                    "note": "이 날짜의 출결 기록이 없습니다."}
        absent = []
        present = 0
        for rec in records:
            if rec["status"] != "absent":
                present += 1
                continue
            student = self._student(rec["student_id"])
            cls_info = self.raw["classes"][student["class"]]
            absent.append({
                "student": student["name"],
                "grade": student["grade"],
                "class": student["class"],
                "absence_reason": rec["reason"],
                "excused": rec["excused"],
                "already_made_up": rec["already_made_up"],
                "missed_lesson": rec["missed_lesson"],
                "lesson_matters": rec["lesson_matters"],
                "note": rec.get("note", ""),
                "parent_label": student["parent_label"],
                "makeup_slots": cls_info["makeup_slots"],
            })
        return {"date": date, "found": True, "absent": absent, "present_count": present}

    def parent_phone(self, parent_label: str) -> str:
        for student in self.raw["students"]:
            if student["parent_label"] == parent_label:
                return student["parent_phone"]
        raise KeyError(f"unknown parent label: {parent_label}")
