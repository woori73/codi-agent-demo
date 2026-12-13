"""Phone driver interface and the send-button guard shared by every backend."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any


class SendActionRefused(RuntimeError):
    """Raised when anything tries to tap a send button. The demo never sends messages."""


class NotAnEmulatorError(RuntimeError):
    """Raised when the connected device is not an emulator and real devices are not allowed."""


class UnsafeRecipientError(ValueError):
    """Raised for any SMS recipient that is not one of the demo's fake 010-0000-XXXX numbers."""


_FAKE_NUMBER = re.compile(r"010-0000-\d{4}")


def require_fake_number(number: str) -> str:
    """Only the clearly fake demo numbers (010-0000-XXXX) may ever be put into a composer."""
    if not isinstance(number, str) or not _FAKE_NUMBER.fullmatch(number.strip()):
        raise UnsafeRecipientError(f"refused recipient {number!r}: only fake 010-0000-XXXX numbers are allowed")
    return number.strip()


@dataclass(frozen=True)
class UiNode:
    text: str = ""
    resource_id: str = ""
    content_desc: str = ""
    class_name: str = ""
    clickable: bool = False
    bounds: tuple[int, int, int, int] = (0, 0, 0, 0)
    package: str = ""

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bounds
        return (x1 + x2) // 2, (y1 + y2) // 2

    @property
    def label(self) -> str:
        return self.text or self.content_desc


_SEND_TEXT = re.compile(r"(보내기|전송|\bsend\b)", re.IGNORECASE)
_SEND_ID = re.compile(r"send", re.IGNORECASE)


def is_send_element(node: UiNode) -> bool:
    """True if the element looks like a send button (by text, description or resource id)."""
    if _SEND_TEXT.search(node.text or "") or _SEND_TEXT.search(node.content_desc or ""):
        return True
    return bool(_SEND_ID.search(node.resource_id or ""))


SAVE_LABELS = ("저장", "Save", "SAVE", "완료")


def find_save_button(nodes: list[UiNode]) -> UiNode | None:
    """Find the Save button of an editor screen (labels 저장/Save/완료, or an id ending in save)."""
    for node in nodes:
        if is_send_element(node):
            continue
        if node.text.strip() in SAVE_LABELS or node.content_desc.strip() in SAVE_LABELS:
            return node
    for node in nodes:
        if not is_send_element(node) and re.search(r"[:/]save$", node.resource_id or "", re.IGNORECASE):
            return node
    return None


_EMAIL = re.compile(r"[^\s@]+@[^\s@]+\.[^\s@]+")


def _has_label(nodes: list[UiNode], wanted: str) -> UiNode | None:
    wanted = wanted.strip().lower()
    for node in nodes:
        if node.text.strip().lower() == wanted or node.content_desc.strip().lower() == wanted:
            return node
    return None


def select_calendar_account(
    dump: Callable[[], list[UiNode]], tap: Callable[[UiNode], None], account: str
) -> tuple[bool, str]:
    """Make sure the open event editor targets the demo calendar account.

    1. If the account is already shown on the editor, done.
    2. Otherwise tap the account/calendar selector (the email-looking text on the editor),
       pick the demo account from the list, and check the editor again.
    Returns (confirmed, detail). The caller must NOT save unless confirmed is True.
    `detail` never contains the account address, so it is safe to log.
    """
    if not account or not _EMAIL.fullmatch(account.strip()):
        return False, "demo calendar account is not configured (set CODI_DEMO_CALENDAR_ACCOUNT)"
    nodes = dump()
    if _has_label(nodes, account):
        return True, "demo calendar account already selected"
    selector = next((n for n in nodes if _EMAIL.fullmatch(n.label.strip())), None)
    if selector is None:
        return False, "could not find a calendar/account selector or the demo account on screen"
    tap(selector)
    choice = _has_label(dump(), account)
    if choice is None:
        return False, "demo calendar account is not in the calendar list on this phone"
    tap(choice)
    if _has_label(dump(), account):
        return True, "selected the demo calendar account"
    return False, "tried to select the demo calendar account but could not confirm it on the editor"


class PhoneDriver(ABC):
    """What the agent's phone tools can do. There is intentionally no `send` method."""

    name = "abstract"

    def tap(self, node: UiNode) -> None:
        """The only tap entry point. Refuses any send-like element before touching the device."""
        if is_send_element(node):
            raise SendActionRefused(
                f"refused to tap send-like element (text={node.text!r}, id={node.resource_id!r}, "
                f"desc={node.content_desc!r}); sending is always left to the human"
            )
        self._tap_node(node)

    @abstractmethod
    def _tap_node(self, node: UiNode) -> None: ...

    @abstractmethod
    def ensure_safe_device(self) -> dict[str, Any]: ...

    @abstractmethod
    def add_calendar_event(self, title: str, begin: datetime, end: datetime, description: str) -> dict[str, Any]: ...

    @abstractmethod
    def prepare_sms(self, number: str, body: str) -> dict[str, Any]: ...

    @abstractmethod
    def read_screen(self) -> list[str]: ...

    def remove_calendar_event(self, title: str, begin: datetime) -> dict[str, Any]:
        """Deleting is left to the human on real devices: by default nothing is touched."""
        return {"removed": False, "stopped": True,
                "detail": "this backend does not automate deletion; please delete the event in the Calendar app"}


class FlakyScreenDriver(PhoneDriver):
    """Fault injection wrapper: the first `empty_reads` screen reads return nothing.

    Used for the "screen-read retry" case so the retry path is reproducible on any backend.
    It is recorded in the run log as an injected fault.
    """

    def __init__(self, inner: PhoneDriver, empty_reads: int = 1) -> None:
        self.inner = inner
        self.empty_reads_left = empty_reads
        self.name = f"{inner.name}+empty-first-read"

    def _tap_node(self, node: UiNode) -> None:
        self.inner.tap(node)

    def ensure_safe_device(self) -> dict[str, Any]:
        return self.inner.ensure_safe_device()

    def add_calendar_event(self, title, begin, end, description):
        return self.inner.add_calendar_event(title, begin, end, description)

    def prepare_sms(self, number, body):
        return self.inner.prepare_sms(number, body)

    def remove_calendar_event(self, title, begin):
        return self.inner.remove_calendar_event(title, begin)

    def read_screen(self) -> list[str]:
        if self.empty_reads_left > 0:
            self.empty_reads_left -= 1
            return []
        return self.inner.read_screen()
