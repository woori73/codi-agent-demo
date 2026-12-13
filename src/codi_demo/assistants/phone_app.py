"""Driving assistant apps on the phone (one foreground screen, several apps).

dispatch: open the app with the question (SEND intent / deep link / launch and type), find the
input field and send button, tap send, return without waiting. Before the first run on a
device, locators are discovered from `uiautomator dump` with simple heuristics and saved in
the how-to memory; later runs use the saved locators directly and fall back to discovery once
if a saved locator no longer matches. Nothing here is app-specific: any AI app added in
data/assistants(.local).json is learned the same way.

poll: bring the app to the front, read the reply area, and report the reply once the text is
the same on two reads in a row (stable).

Safety: only packages listed as assistants may be tapped/sent to, never messaging apps
(MESSAGING_PACKAGES), and only after the human approved the question (see tools.py).
"""

from __future__ import annotations

import hashlib
import re
import shlex
from typing import Any, Protocol
from urllib.parse import quote

from ..phone.base import UiNode
from .base import MESSAGING_PACKAGES, AssistantBackend, AssistantDispatchError, AssistantSpec, Clock, Reply
from .howto import HowtoMemory

SEND_PATTERN = re.compile(r"send|보내기|전송|submit|제출|arrow_?up|질문하기", re.IGNORECASE)
NOT_SEND_PATTERN = re.compile(r"voice|mic|음성|마이크|attach|첨부|camera|카메라|image|사진|plus|더보기|menu|메뉴",
                              re.IGNORECASE)
MIN_REPLY_CHARS = 15


class AssistantPhone(Protocol):
    def device_id(self) -> str: ...
    def launch(self, package: str, method: str, text: str, deep_link: str = "") -> None: ...
    def resume(self, package: str) -> None: ...
    def dump(self) -> list[UiNode]: ...
    def tap(self, node: UiNode, package: str) -> None: ...
    def type_text(self, text: str) -> None: ...


# --- heuristics (pure functions) -------------------------------------------------------

def _in_app(nodes: list[UiNode], package: str) -> list[UiNode]:
    return [n for n in nodes if not n.package or n.package == package]


def _is_input(n: UiNode) -> bool:
    return "EditText" in n.class_name


def _overlaps_question(text: str, question: str) -> bool:
    t, q = text.strip(), question.strip()
    if not t or not q:
        return False
    return t in q or q[:20] in t


def find_input(nodes: list[UiNode], package: str, question: str = "") -> UiNode | None:
    edits = [n for n in _in_app(nodes, package) if _is_input(n)]
    if not edits:
        return None
    prefilled = [n for n in edits if question and question[:12] in n.text]
    return (prefilled or sorted(edits, key=lambda n: n.bounds[3]))[-1]


def send_score(n: UiNode, input_node: UiNode | None) -> int:
    hay = " ".join((n.resource_id, n.content_desc, n.text))
    score = 0
    if SEND_PATTERN.search(hay):
        score += 3
    if NOT_SEND_PATTERN.search(hay):
        score -= 5
    if n.clickable:
        score += 1
    if input_node is not None:
        cy, iy1, iy2 = n.center[1], input_node.bounds[1], input_node.bounds[3]
        if iy1 - 80 <= cy <= iy2 + 80:
            score += 1
        if n.bounds[0] >= input_node.bounds[0]:
            score += 1
    return score


def find_send(nodes: list[UiNode], package: str, input_node: UiNode | None = None) -> UiNode | None:
    cands = [n for n in _in_app(nodes, package) if n != input_node and not _is_input(n)]
    scored = sorted(((send_score(n, input_node), i, n) for i, n in enumerate(cands)), key=lambda x: (x[0], x[1]))
    if not scored or scored[-1][0] < 4:
        return None
    return scored[-1][2]


def find_reply(nodes: list[UiNode], package: str, question: str) -> UiNode | None:
    texts = [n for n in _in_app(nodes, package) if not _is_input(n) and len(n.text.strip()) >= MIN_REPLY_CHARS
             and not _overlaps_question(n.text, question) and not SEND_PATTERN.fullmatch(n.text.strip())]
    if not texts:
        return None
    return max(texts, key=lambda n: (n.bounds[3], len(n.text)))


def locator_for(node: UiNode, kind: str) -> dict[str, str]:
    if node.resource_id:
        return {"by": "id", "value": node.resource_id}
    if node.content_desc and kind != "reply":
        return {"by": "desc", "value": node.content_desc}
    if kind == "reply":
        return {"by": "longest_text", "value": ""}
    return {"by": "class", "value": node.class_name}


def locate(nodes: list[UiNode], loc: dict[str, str] | None, package: str) -> UiNode | None:
    """Last node on screen matching a saved locator (chat apps put the newest at the bottom)."""
    if not loc:
        return None
    by, value = loc.get("by"), loc.get("value", "")
    key = {"id": lambda n: n.resource_id == value, "desc": lambda n: n.content_desc == value,
           "class": lambda n: n.class_name == value}.get(by)
    if key is None:
        return None
    hits = [n for n in _in_app(nodes, package) if key(n)]
    return hits[-1] if hits else None


def locate_reply(nodes: list[UiNode], loc: dict[str, str] | None, package: str, question: str) -> UiNode | None:
    if not loc:
        return None
    if loc.get("by") == "longest_text":
        return find_reply(nodes, package, question)
    by_id = [n for n in _in_app(nodes, package) if loc.get("by") == "id" and n.resource_id == loc.get("value")
             and n.text.strip() and not _overlaps_question(n.text, question)]
    return by_id[-1] if by_id else None


# --- backend -----------------------------------------------------------------------------

class PhoneAppBackend(AssistantBackend):
    def __init__(self, spec: AssistantSpec, phone: AssistantPhone, memory: HowtoMemory | None, clock: Clock,
                 settle_attempts: int = 6, wait_s: float = 1.0, memory_attempts: int = 4) -> None:
        super().__init__(spec)
        self.phone = phone
        self.memory = memory or HowtoMemory()
        self.clock = clock
        self.settle_attempts = settle_attempts
        self.wait_s = wait_s
        self.memory_attempts = memory_attempts
        self.device = ""
        self.question = ""
        self._last: str | None = None
        self._sent = False

    # dispatch -------------------------------------------------------------------------
    def _wait_for(self, loc: dict[str, str]) -> UiNode | None:
        for i in range(self.memory_attempts):
            node = locate(self.phone.dump(), loc, self.spec.package)
            if node is not None:
                return node
            if i + 1 < self.memory_attempts:
                self.clock.sleep(self.wait_s)
        return None

    def _settled_screen(self, question: str) -> tuple[UiNode | None, UiNode | None]:
        prev, inp, snd = None, None, None
        for i in range(self.settle_attempts):
            nodes = self.phone.dump()
            sig = tuple((n.resource_id, n.label, n.bounds) for n in nodes)
            inp = find_input(nodes, self.spec.package, question)
            snd = find_send(nodes, self.spec.package, inp)
            if inp is not None and snd is not None and sig == prev:
                break
            prev = sig
            if i + 1 < self.settle_attempts:
                self.clock.sleep(self.wait_s)
        return inp, snd

    def _discover_and_send(self, question: str, method: str) -> str:
        inp, snd = self._settled_screen(question)
        if inp is None or snd is None:
            raise AssistantDispatchError(f"{self.label}: could not find the input field / send button on screen")
        if question[:12] not in inp.text:
            # The app ignored the shared text: type it, and remember that this app needs typing.
            self.phone.tap(inp, self.spec.package)
            self.phone.type_text(question)
            method = "launch_and_type"
            nodes = self.phone.dump()
            inp = find_input(nodes, self.spec.package, question) or inp
            snd = find_send(nodes, self.spec.package, inp) or snd
        self.phone.tap(snd, self.spec.package)
        after = self.phone.dump()  # verify: the question left the input field
        left = find_input(after, self.spec.package)
        if left is not None and question[:12] in left.text:
            raise AssistantDispatchError(f"{self.label}: tapped a send candidate but the question is still in the input")
        self.memory.learn(self.device, self.id, launch_method=method, input=locator_for(inp, "input"),
                          send=locator_for(snd, "send"))
        return method

    def dispatch(self, question: str) -> None:
        t0 = self.clock.now()
        self.question = question
        self.device = self.phone.device_id()
        entry = self.memory.get(self.device, self.id)
        if entry is None and self.spec.selectors.get("send"):
            entry = {"launch_method": self.spec.launch_method, **self.spec.selectors}
        method = (entry or {}).get("launch_method") or self.spec.launch_method
        self.phone.launch(self.spec.package, method, question, self.spec.launch.get("deep_link", ""))
        mode = "discovery"
        if entry is not None:
            if method == "launch_and_type":
                field = self._wait_for(entry.get("input") or {})
                if field is not None:
                    self.phone.tap(field, self.spec.package)
                    self.phone.type_text(question)
            node = self._wait_for(entry["send"])
            if node is not None:
                self.phone.tap(node, self.spec.package)
                self.memory.count(self.device, self.id, "hits")
                mode = "memory"
            else:
                self.memory.count(self.device, self.id, "fallbacks")
                mode = "fallback"
        else:
            self.memory.count(self.device, self.id, "misses")
        if mode != "memory":
            method = self._discover_and_send(question, method)
        self._sent = True
        self.dispatched_at = self.clock.now()
        self.timing = {"mode": mode, "launch_method": method, "dispatch_s": round(self.dispatched_at - t0, 2)}
        self.memory.record_run(self.device, self.id, dict(self.timing))

    # poll -----------------------------------------------------------------------------
    def poll(self) -> Reply | None:
        if not self._sent:
            return None
        self.phone.resume(self.spec.package)
        nodes = self.phone.dump()
        entry = self.memory.get(self.device, self.id) or {}
        node, how = locate_reply(nodes, entry.get("reply"), self.spec.package, self.question), "memory"
        if node is None:
            node, how = find_reply(nodes, self.spec.package, self.question), "heuristic"
        if node is None:
            self._last = None
            return None
        text = node.text.strip()
        if text != self._last:
            self._last = text
            return None
        if how == "heuristic":
            self.memory.learn(self.device, self.id, reply=locator_for(node, "reply"))
        self.timing["reply_detect"] = how
        return Reply(text)


# --- real phone over adb ----------------------------------------------------------------

def send_intent_command(package: str, text: str) -> str:
    parts = ["am", "start", "-a", "android.intent.action.SEND", "-t", "text/plain",
             "--es", "android.intent.extra.TEXT", text.replace("\n", " "), "-p", package]
    return " ".join(shlex.quote(p) for p in parts)


def deep_link_command(package: str, template: str, text: str) -> str:
    url = template.replace("{q}", quote(text.replace("\n", " ")))
    parts = ["am", "start", "-a", "android.intent.action.VIEW", "-d", url, "-p", package]
    return " ".join(shlex.quote(p) for p in parts)


def launcher_command(package: str) -> str:
    return " ".join(shlex.quote(p) for p in ["monkey", "-p", package, "-c", "android.intent.category.LAUNCHER", "1"])


def adb_input_text(text: str) -> str:
    """`adb shell input text` argument. It cannot type non-ASCII (Korean): refuse clearly."""
    if not text.isascii():
        raise AssistantDispatchError("this app ignored the shared text and adb cannot type Korean; "
                                     "use an app that accepts the SEND intent text, or a deep link")
    return shlex.quote(text.replace(" ", "%s"))


class AdbAssistantPhone:
    """AssistantPhone on a real phone/emulator through an `AdbPhoneDriver` (its safety checks apply)."""

    def __init__(self, driver: Any, allowed_packages: frozenset[str]) -> None:
        self.driver = driver
        self.allowed = frozenset(p for p in allowed_packages if p not in MESSAGING_PACKAGES)
        self._front = ""
        self._device = ""

    def device_id(self) -> str:
        if not self._device:
            info = self.driver.ensure_safe_device()
            serial = self.driver._getprop("ro.serialno") or info["device"]
            digest = hashlib.sha256(serial.encode()).hexdigest()[:8]
            self._device = f"{re.sub(r'[^A-Za-z0-9_-]', '', info.get('model') or 'device')}-{digest}"
        return self._device

    def _check(self, package: str) -> None:
        if package not in self.allowed:
            raise AssistantDispatchError(f"refused: {package} is not a configured AI assistant app")

    def launch(self, package: str, method: str, text: str, deep_link: str = "") -> None:
        self._check(package)
        self.driver.ensure_safe_device()
        if method == "send_intent":
            cmd = send_intent_command(package, text)
        elif method == "deep_link" and deep_link:
            cmd = deep_link_command(package, deep_link, text)
        else:
            cmd = launcher_command(package)
        self.driver._adb("shell", cmd)
        self._front = package

    def resume(self, package: str) -> None:
        self._check(package)
        if self._front != package:
            self.driver._adb("shell", launcher_command(package))  # brings the task back, re-sends nothing
            self._front = package

    def dump(self) -> list[UiNode]:
        return self.driver.dump_ui()

    def tap(self, node: UiNode, package: str) -> None:
        """Tap inside an AI assistant app. The general PhoneDriver.tap refuses every send-like
        button (SMS safety); this path may tap an AI app's send button, and only that."""
        self._check(package)
        if node.package != package:
            raise AssistantDispatchError(f"refused: element belongs to {node.package or 'unknown'}, not {package}")
        self.driver._tap_node(node)

    def type_text(self, text: str) -> None:
        self.driver._adb("shell", "input text " + adb_input_text(text))
