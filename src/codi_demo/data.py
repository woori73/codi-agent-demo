"""Read-only access to the fake data under data/ (students, profile, learning history,
calendar, problem bank, graded sheets). Everything here is fictional."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_ROOT / "data"

# Korea has no daylight saving time, so a fixed offset is exact and needs no tzdata on Windows.
KST = timezone(timedelta(hours=9), name="KST")


def _load(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


@dataclass
class Workspace:
    """The fake world the agent works in. `profile` can be swapped for personalization runs."""

    data_dir: Path
    profile: dict[str, Any]
    students: dict[str, Any]
    history: dict[str, Any]
    calendar: dict[str, Any]
    bank: dict[str, Any]

    @classmethod
    def load(cls, data_dir: str | Path = DEFAULT_DATA_DIR, profile_path: str | Path | None = None) -> "Workspace":
        d = Path(data_dir)
        return cls(
            data_dir=d,
            profile=_load(Path(profile_path) if profile_path else d / "profile.json"),
            students=_load(d / "students.json"),
            history=_load(d / "learning_history.json"),
            calendar=_load(d / "calendar.json"),
            bank=_load(d / "problem_bank.json"),
        )

    # --- files -----------------------------------------------------------------------
    def resolve(self, file: str) -> Path:
        """Resolve a sheet path; only files inside the data directory may be read."""
        p = Path(file)
        candidates = [p] if p.is_absolute() else [REPO_ROOT / p, self.data_dir / p, self.data_dir.parent / p]
        for c in candidates:
            c = c.resolve()
            if c.is_file() and self.data_dir.resolve() in c.parents:
                return c
        raise FileNotFoundError(f"no such sheet inside the data directory: {file}")

    def sheet(self, file: str) -> tuple[dict[str, Any], str]:
        """(sheet content, sha256 of the file bytes). The hash identifies duplicates."""
        path = self.resolve(file)
        raw = path.read_bytes()
        return json.loads(raw.decode("utf-8")), hashlib.sha256(raw).hexdigest()[:16]

    # --- lookups ---------------------------------------------------------------------
    def student(self, label: str) -> dict[str, Any]:
        for s in self.students["students"]:
            if s["label"] == label:
                return s
        raise KeyError(f"unknown student label: {label}")

    def learning_history(self, label: str) -> dict[str, Any]:
        """Past wrong answers by concept, explanation styles tried, resolved or not. No phone numbers."""
        s = self.student(label)
        h = self.history["students"].get(label, {"concepts": {}})
        return {"student": label, "grade": s["grade"], "subject": s["subject"], "parent_label": s["parent_label"],
                "concepts": h["concepts"]}

    def problems(self, concept: str) -> dict[str, Any]:
        c = self.bank["concepts"].get(concept)
        if c is None:
            return {"concept": concept, "found": False, "problems": [], "explanations": {}}
        return {"concept": concept, "found": True, **c}

    def parent_phone(self, parent_label: str) -> str:
        for s in self.students["students"]:
            if s["parent_label"] == parent_label:
                return s["parent_phone"]
        raise KeyError(f"unknown parent label: {parent_label}")
