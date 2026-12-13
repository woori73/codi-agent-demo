from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import quoteattr

import pytest

from codi_demo.data import Dataset

DATA = Path(__file__).resolve().parents[1] / "data" / "sample_attendance.json"


@pytest.fixture
def dataset() -> Dataset:
    return Dataset.load(DATA)


def ui_xml(*nodes: dict) -> str:
    """Build a uiautomator-style dump. Each node: text, resource-id, content-desc, bounds."""
    body = "".join(
        "<node " + " ".join(f"{k}={quoteattr(str(v))}" for k, v in n.items()) + " />" for n in nodes
    )
    return ("<?xml version='1.0' encoding='UTF-8' standalone='yes' ?>"
            f"<hierarchy rotation=\"0\">{body}</hierarchy>")


class FakeAdb:
    """Scripted stand-in for the adb binary. Records every command it receives."""

    def __init__(self, serial="emulator-5554", qemu="1", model="sdk_gphone64_x86_64", screens=None):
        self.serial = serial
        self.props = {"ro.kernel.qemu": qemu, "ro.boot.qemu": "", "ro.product.model": model}
        self.screens = list(screens or [])  # successive uiautomator dumps
        self.current = ui_xml()
        self.calls: list[list[str]] = []

    def __call__(self, cmd: list[str]) -> str:
        self.calls.append(cmd)
        args = cmd[3:] if len(cmd) > 2 and cmd[1] == "-s" else cmd[1:]
        if args == ["devices"]:
            return f"List of devices attached\n{self.serial}\tdevice\n"
        if args[:2] == ["shell", "getprop"]:
            return self.props.get(args[2], "") + "\n"
        if args[:3] == ["shell", "uiautomator", "dump"]:
            if self.screens:
                self.current = self.screens.pop(0)
            return "UI hierchary dumped to: /sdcard/codi_demo_ui.xml\n"
        if args[:2] == ["exec-out", "cat"]:
            return self.current
        return ""

    def shell_commands(self) -> list[str]:
        return [" ".join(c[c.index("shell") + 1:]) for c in self.calls if "shell" in c]

    def taps(self) -> list[str]:
        return [s for s in self.shell_commands() if s.startswith("input tap")]
