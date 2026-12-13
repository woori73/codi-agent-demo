"""Learned how-to memory ("빨리 익히기"): how to drive each assistant app on each device.

Per device+app it keeps the input field, send button and reply locators, the launch method
that worked, and measured durations of every run. The first run discovers and saves; later
runs go straight to execution. Stored as a local JSON file (default state/howto_memory.json,
git-ignored). The device key is the model name plus a short hash of the serial, never the
serial itself.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from ..data import KST


class HowtoMemory:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.data: dict[str, Any] = {"apps": {}}
        if self.path and self.path.is_file():
            self.data.update(json.loads(self.path.read_text(encoding="utf-8")))

    @staticmethod
    def key(device: str, app: str) -> str:
        return f"{device}::{app}"

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self.path)

    def reset(self) -> None:
        self.data = {"apps": {}}
        self.save()

    def get(self, device: str, app: str) -> dict[str, Any] | None:
        """The learned entry, or None when this app was never driven on this device."""
        entry = self.data["apps"].get(self.key(device, app))
        return entry if entry and entry.get("send") else None

    def _entry(self, device: str, app: str) -> dict[str, Any]:
        return self.data["apps"].setdefault(self.key(device, app), {
            "device": device, "app": app, "launch_method": "", "input": None, "send": None, "reply": None,
            "hits": 0, "misses": 0, "fallbacks": 0, "runs": [], "updated_at": ""})

    def learn(self, device: str, app: str, **locators: Any) -> dict[str, Any]:
        """Save what discovery found (launch_method, input, send, reply)."""
        entry = self._entry(device, app)
        entry.update({k: v for k, v in locators.items() if v is not None})
        entry["updated_at"] = datetime.now(KST).isoformat(timespec="seconds")
        self.save()
        return entry

    def count(self, device: str, app: str, what: str) -> None:
        self._entry(device, app)[what] += 1
        self.save()

    def record_run(self, device: str, app: str, run: dict[str, Any]) -> None:
        """Append measured durations: {mode: discovery|memory|fallback, dispatch_s, reply_detect, ...}."""
        self._entry(device, app)["runs"].append(
            {"at": datetime.now(KST).isoformat(timespec="seconds"), **run})
        self.save()

    def runs(self, device: str, app: str) -> list[dict[str, Any]]:
        entry = self.data["apps"].get(self.key(device, app))
        return list(entry["runs"]) if entry else []


def timing_rows(memory: HowtoMemory, device: str, apps: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """First vs latest dispatch time per app (for the 1st-vs-2nd run table)."""
    rows = []
    for app_id, label in apps:
        runs = memory.runs(device, app_id)
        if not runs:
            continue
        first, last = runs[0], runs[-1]
        speedup = (first["dispatch_s"] / last["dispatch_s"]) if len(runs) > 1 and last["dispatch_s"] else None
        rows.append({"app": app_id, "label": label, "runs": len(runs),
                     "first_mode": first["mode"], "first_s": round(first["dispatch_s"], 1),
                     "latest_mode": last["mode"], "latest_s": round(last["dispatch_s"], 1),
                     "speedup": round(speedup, 1) if speedup else None})
    return rows


def timing_table_md(rows: list[dict[str, Any]], virtual_time: bool) -> str:
    unit = "단위: 초, 가상 시간 (가짜 실행)" if virtual_time else "단위: 초, 실제 휴대폰"
    lines = [f"# 비서 앱 다루기: 1회차 vs 최근 ({unit})", "",
             "| 앱 | 실행 횟수 | 1회차 방법 | 1회차 보내기 | 최근 방법 | 최근 보내기 | 빨라진 배수 |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['label']} | {r['runs']} | {r['first_mode']} | {r['first_s']} | {r['latest_mode']} | "
                     f"{r['latest_s']} | {('x' + str(r['speedup'])) if r['speedup'] else '-'} |")
    lines += ["", "discovery = 화면을 읽어 입력칸·보내기 버튼·답 위치를 찾음 · memory = 익힌 위치로 바로 실행 · "
              "fallback = 익힌 위치가 맞지 않아 한 번 다시 찾음"]
    return "\n".join(lines) + "\n"
