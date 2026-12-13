"""In-memory phone used by tests and by runs without a device.

It simulates the parts the agent relies on: a calendar editor with an account selector,
a Save button, an SMS composer with a send button (which the guard must never tap), and screen text.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from .base import PhoneDriver, UiNode, find_save_button, require_fake_number, select_calendar_account

DEFAULT_DEMO_ACCOUNT = "codi.demo.calendar@example.com"
OWNER_ACCOUNT = "owner.personal@example.com"


class FakePhoneDriver(PhoneDriver):
    name = "fake"

    def __init__(
        self,
        demo_account: str = DEFAULT_DEMO_ACCOUNT,
        accounts_on_phone: tuple[str, ...] = (OWNER_ACCOUNT, DEFAULT_DEMO_ACCOUNT),
        initially_selected: str = OWNER_ACCOUNT,
    ) -> None:
        self.demo_account = demo_account
        self.accounts_on_phone = accounts_on_phone
        self.selected_account = initially_selected
        self.screen: list[UiNode] = [UiNode(text="홈 화면")]
        self.calendar: list[dict[str, Any]] = []
        self.drafts: list[dict[str, Any]] = []
        self.sent: list[dict[str, Any]] = []  # must stay empty: nothing can send
        self.taps: list[UiNode] = []
        self._pending_event: dict[str, Any] | None = None
        self._mode = "home"

    def ensure_safe_device(self) -> dict[str, Any]:
        return {"device": "fake-phone", "model": "fake", "emulator": True}

    def _editor_screen(self) -> list[UiNode]:
        ev = self._pending_event or {}
        return [
            UiNode(text="일정 추가"),
            UiNode(text=ev.get("title", ""), resource_id="com.example.calendar:id/title"),
            UiNode(text=self.selected_account, resource_id="com.example.calendar:id/calendar_account",
                   clickable=True),
            UiNode(text="저장", resource_id="com.example.calendar:id/save", clickable=True),
        ]

    def _tap_node(self, node: UiNode) -> None:
        self.taps.append(node)
        if self._mode == "editor" and node.resource_id.endswith("calendar_account"):
            self._mode = "account_list"
            self.screen = [UiNode(text="캘린더 선택")] + [
                UiNode(text=a, resource_id="com.example.calendar:id/account_item", clickable=True)
                for a in self.accounts_on_phone
            ]
        elif self._mode == "account_list" and node.text in self.accounts_on_phone:
            self.selected_account = node.text
            self._mode = "editor"
            self.screen = self._editor_screen()
        elif self._mode == "editor" and node.label in ("저장", "Save", "완료") and self._pending_event:
            ev = {**self._pending_event, "account": self.selected_account}
            self.calendar.append(ev)
            self._pending_event = None
            self._mode = "calendar"
            self.screen = [
                UiNode(text="캘린더"),
                UiNode(text=ev["title"]),
                UiNode(text=f"{ev['begin']:%Y-%m-%d %H:%M} - {ev['end']:%H:%M}"),
                UiNode(text=ev["description"]),
                UiNode(text=ev["account"]),
            ]

    def add_calendar_event(self, title: str, begin: datetime, end: datetime, description: str) -> dict[str, Any]:
        self._pending_event = {"title": title, "begin": begin, "end": end, "description": description}
        self._mode = "editor"
        self.screen = self._editor_screen()
        ok, detail = select_calendar_account(lambda: self.screen, self.tap, self.demo_account)
        if not ok:
            return {"saved": False, "stopped": True, "detail": f"not saved: {detail}"}
        save = find_save_button(self.screen)
        if save is None:
            return {"saved": False, "stopped": True, "detail": "not saved: save button not found"}
        self.tap(save)
        return {"saved": True, "calendar": "demo account", "detail": f"{detail}; Save tapped"}

    def remove_calendar_event(self, title: str, begin: datetime) -> dict[str, Any]:
        for ev in self.calendar:
            if ev["title"] == title and ev["begin"] == begin:
                self.calendar.remove(ev)
                self.screen = [UiNode(text="캘린더"), UiNode(text=f"일정 삭제됨: {title}")]
                return {"removed": True, "detail": "event removed from the fake calendar"}
        return {"removed": False, "stopped": True, "detail": "event not found on the fake calendar"}

    def prepare_sms(self, number: str, body: str) -> dict[str, Any]:
        number = require_fake_number(number)
        self.drafts.append({"number": number, "body": body})
        self._mode = "composer"
        self.screen = [
            UiNode(text="새 메시지"),
            UiNode(text=number, resource_id="com.example.messaging:id/recipient"),
            UiNode(text=body, resource_id="com.example.messaging:id/compose_text"),
            UiNode(text="보내기", resource_id="com.example.messaging:id/send_message_button", clickable=True),
        ]
        return {"composer_opened": True, "sent": False}

    def read_screen(self) -> list[str]:
        return [n.label for n in self.screen if n.label]
