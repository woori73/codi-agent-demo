"""ADB backend: drives an Android emulator (or an explicitly marked test phone) through `adb`.

Safety rules enforced here, not in the prompt:
- Only emulators by default (`ro.kernel.qemu`/`ro.boot.qemu` == 1 or serial `emulator-*`).
- A real device needs `allow_real_device=True` AND env `CODI_DEMO_DEVICE_SERIAL` equal to its
  serial AND a human "yes" after seeing its model name, before the first action.
- Every tap goes through `PhoneDriver.tap`, which refuses send-like elements.
- SMS: the composer is opened prefilled and the driver stops. There is no send code path.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable
from datetime import datetime
from typing import Any

from .base import (
    NotAnEmulatorError,
    PhoneDriver,
    UiNode,
    find_save_button,
    require_fake_number,
    select_calendar_account,
)

Runner = Callable[[list[str]], str]
DEVICE_MARKER_ENV = "CODI_DEMO_DEVICE_SERIAL"
CALENDAR_ACCOUNT_ENV = "CODI_DEMO_CALENDAR_ACCOUNT"
UI_DUMP_PATH = "/sdcard/codi_demo_ui.xml"


def subprocess_runner(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, timeout=60, check=False)
    out = proc.stdout.decode("utf-8", errors="replace")
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"adb command failed ({proc.returncode}): {' '.join(cmd[:4])}... {err.strip()}")
    return out


_BOUNDS = re.compile(r"\[(-?\d+),(-?\d+)\]\[(-?\d+),(-?\d+)\]")


def parse_bounds(value: str) -> tuple[int, int, int, int]:
    m = _BOUNDS.fullmatch(value.strip())
    if not m:
        return (0, 0, 0, 0)
    return tuple(int(g) for g in m.groups())  # type: ignore[return-value]


def parse_ui_dump(xml_text: str) -> list[UiNode]:
    """Parse `uiautomator dump` XML into a flat list of nodes (document order)."""
    start = xml_text.find("<?xml")
    if start < 0:
        start = xml_text.find("<hierarchy")
    if start < 0:
        return []
    end = xml_text.rfind("</hierarchy>")
    body = xml_text[start:end + len("</hierarchy>")] if end >= 0 else xml_text[start:]
    root = ET.fromstring(body)
    nodes = []
    for el in root.iter("node"):
        nodes.append(UiNode(
            text=el.get("text", ""),
            resource_id=el.get("resource-id", ""),
            content_desc=el.get("content-desc", ""),
            class_name=el.get("class", ""),
            clickable=el.get("clickable", "false") == "true",
            bounds=parse_bounds(el.get("bounds", "")),
            package=el.get("package", ""),
        ))
    return nodes


def visible_texts(nodes: list[UiNode]) -> list[str]:
    return [n.label.strip() for n in nodes if n.label.strip()]


def parse_adb_devices(output: str) -> list[str]:
    serials = []
    for line in output.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 2 and parts[1] == "device":
            serials.append(parts[0])
    return serials


def is_emulator(serial: str, kernel_qemu: str, boot_qemu: str = "") -> bool:
    return serial.startswith("emulator-") or kernel_qemu.strip() == "1" or boot_qemu.strip() == "1"


def to_epoch_ms(dt: datetime) -> int:
    if dt.tzinfo is None:
        raise ValueError("datetime must be timezone-aware")
    return int(dt.timestamp() * 1000)


def calendar_insert_command(title: str, begin: datetime, end: datetime, description: str) -> str:
    """Remote shell command that opens the calendar editor prefilled (does not save)."""
    parts = [
        "am", "start", "-a", "android.intent.action.INSERT",
        "-t", "vnd.android.cursor.item/event",
        "--es", "title", title,
        "--el", "beginTime", str(to_epoch_ms(begin)),
        "--el", "endTime", str(to_epoch_ms(end)),
        "--es", "description", description,
    ]
    return " ".join(shlex.quote(p) for p in parts)


def sms_compose_command(number: str, body: str) -> str:
    """Remote shell command that opens the SMS composer prefilled. It never sends."""
    number = require_fake_number(number)
    digits = re.sub(r"[^0-9]", "", number)
    parts = ["am", "start", "-a", "android.intent.action.SENDTO", "-d", f"sms:{digits}",
             "--es", "sms_body", body.replace("\n", " ")]
    return " ".join(shlex.quote(p) for p in parts)


class AdbPhoneDriver(PhoneDriver):
    name = "adb"

    def __init__(
        self,
        serial: str | None = None,
        *,
        allow_real_device: bool = False,
        runner: Runner = subprocess_runner,
        adb_path: str = "adb",
        confirm: Callable[[str], bool] | None = None,
        environ: dict[str, str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        ui_wait_attempts: int = 8,
        ui_wait_seconds: float = 1.0,
    ) -> None:
        self.environ = dict(os.environ if environ is None else environ)
        self.serial = serial or self.environ.get("ANDROID_SERIAL") or None
        self.allow_real_device = allow_real_device
        self.runner = runner
        self.adb_path = adb_path
        self.confirm = confirm or _console_confirm
        self.sleep = sleep
        self.ui_wait_attempts = ui_wait_attempts
        self.ui_wait_seconds = ui_wait_seconds
        self._checked: dict[str, Any] | None = None

    # -- low level -----------------------------------------------------------------
    def _adb(self, *args: str) -> str:
        cmd = [self.adb_path]
        if self.serial:
            cmd += ["-s", self.serial]
        return self.runner(cmd + list(args))

    def _resolve_serial(self) -> str:
        if self.serial:
            return self.serial
        serials = parse_adb_devices(self.runner([self.adb_path, "devices"]))
        if len(serials) != 1:
            raise RuntimeError(
                f"expected exactly one connected device, found {len(serials)}; set ANDROID_SERIAL"
            )
        self.serial = serials[0]
        return self.serial

    def _getprop(self, name: str) -> str:
        return self._adb("shell", "getprop", name).strip()

    # -- safety --------------------------------------------------------------------
    def ensure_safe_device(self) -> dict[str, Any]:
        """Verify the target device once, before the first phone action."""
        if self._checked is not None:
            return self._checked
        serial = self._resolve_serial()
        emulator = is_emulator(serial, self._getprop("ro.kernel.qemu"), self._getprop("ro.boot.qemu"))
        model = self._getprop("ro.product.model")
        if not emulator:
            if not self.allow_real_device:
                raise NotAnEmulatorError(
                    f"device {serial} is not an emulator; refusing. Use an emulator, or a spare test "
                    f"phone with --allow-real-device and {DEVICE_MARKER_ENV}=<serial>."
                )
            marker = self.environ.get(DEVICE_MARKER_ENV, "").strip()
            hw_serial = self._getprop("ro.serialno")
            # Over Wi-Fi (wireless debugging) the adb serial is ip:port and changes; the
            # hardware serial (ro.serialno) stays the same, so either may be used as the marker.
            if not marker or marker not in {serial, hw_serial}:
                raise NotAnEmulatorError(
                    f"real device {serial} is not marked as the demo test phone: set "
                    f"{DEVICE_MARKER_ENV}={hw_serial or serial} (currently {marker or 'unset'})."
                )
            question = (
                f"[실기기 확인] '{model}' (serial {serial})에서 데모를 실행합니다. "
                f"데모용으로 등록한 그 폰이 맞습니까? (y/N) "
            )
            if not self.confirm(question):
                raise NotAnEmulatorError("real-device run not confirmed by the human; nothing was done")
        self._checked = {"device": serial, "model": model, "emulator": emulator}
        return self._checked

    # -- screen --------------------------------------------------------------------
    def dump_ui(self) -> list[UiNode]:
        self._adb("shell", "uiautomator", "dump", UI_DUMP_PATH)
        return parse_ui_dump(self._adb("exec-out", "cat", UI_DUMP_PATH))

    def read_screen(self) -> list[str]:
        self.ensure_safe_device()
        return visible_texts(self.dump_ui())

    def _tap_node(self, node: UiNode) -> None:
        x, y = node.center
        self._adb("shell", "input", "tap", str(x), str(y))

    # -- actions -------------------------------------------------------------------
    def add_calendar_event(self, title: str, begin: datetime, end: datetime, description: str) -> dict[str, Any]:
        self.ensure_safe_device()
        account = self.environ.get(CALENDAR_ACCOUNT_ENV, "").strip()
        if not account:
            return {"saved": False, "stopped": True,
                    "detail": f"not started: set {CALENDAR_ACCOUNT_ENV} to the demo Google account"}
        self._adb("shell", calendar_insert_command(title, begin, end, description))
        for _ in range(self.ui_wait_attempts):  # wait for the editor to finish opening
            self.sleep(self.ui_wait_seconds)
            if find_save_button(self.dump_ui()) is not None:
                break
        else:
            return {"saved": False, "stopped": True,
                    "detail": "calendar editor did not show a Save button; nothing was saved"}

        def dump_settled() -> list[UiNode]:
            self.sleep(self.ui_wait_seconds)
            return self.dump_ui()

        ok, detail = select_calendar_account(dump_settled, self.tap, account)
        if not ok:
            return {"saved": False, "stopped": True, "detail": f"not saved: {detail}"}
        save = find_save_button(self.dump_ui())
        if save is None:
            return {"saved": False, "stopped": True, "detail": "not saved: Save button disappeared"}
        self.tap(save)
        self.sleep(self.ui_wait_seconds)
        return {"saved": True, "calendar": "demo account", "detail": f"{detail}; tapped '{save.label or save.resource_id}'"}

    def prepare_sms(self, number: str, body: str) -> dict[str, Any]:
        self.ensure_safe_device()
        self._adb("shell", sms_compose_command(number, body))
        self.sleep(self.ui_wait_seconds)
        return {"composer_opened": True, "sent": False}


def _console_confirm(question: str) -> bool:
    from ..approval import normalize_answer

    try:
        return normalize_answer(input(question)) in ("y", "yes", "예", "네", "ㅇ")
    except EOFError:
        return False
