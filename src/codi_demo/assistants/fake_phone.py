"""Simulated phone with AI assistant apps, for --fake-phone runs and tests.

It costs (virtual) time like a real phone: launching an app, `uiautomator dump`, tapping and
switching apps all advance the clock. Each app shows a short loading screen, then a chat
screen with an input field, a voice button (decoy) and a send button. After send, the reply
grows over time (streaming) and is complete after `delay_s`. An app with `accepts_send_text=False`
ignores the shared text (the question must be typed). `ui_version` renames the element ids
(an app update) so a saved locator stops matching.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..phone.base import UiNode
from .base import AssistantDispatchError, Clock

COST = {"launch": 2.0, "dump": 1.5, "tap": 0.3, "resume": 1.0, "type": 1.0}


@dataclass
class FakeApp:
    package: str
    answer: str
    delay_s: float | None = 20.0
    loading_dumps: int = 1
    accepts_send_text: bool = True
    ui_version: int = 1
    # runtime
    input_text: str = ""
    sent_question: str = ""
    sent_at: float | None = None
    dumps_since_launch: int = 0
    sent_log: list[str] = field(default_factory=list)

    def rid(self, name: str) -> str:
        return f"{self.package}:id/{name}" + ("" if self.ui_version == 1 else f"_v{self.ui_version}")


class FakeAssistantPhone:
    name = "fake-assistant-phone"

    def __init__(self, clock: Clock, apps: dict[str, FakeApp], device: str = "fake-phone") -> None:
        self.clock = clock
        self.apps = apps
        self.device = device
        self.front = ""
        self.ops: list[tuple[str, str]] = []

    def device_id(self) -> str:
        return self.device

    def _app(self, package: str) -> FakeApp:
        if package not in self.apps:
            raise AssistantDispatchError(f"app {package} is not installed on the fake phone")
        return self.apps[package]

    def launch(self, package: str, method: str, text: str, deep_link: str = "") -> None:
        app = self._app(package)
        self.clock.sleep(COST["launch"])
        self.ops.append(("launch", package))
        app.dumps_since_launch = 0
        app.sent_question, app.sent_at = "", None
        app.input_text = text if (method in ("send_intent", "deep_link") and app.accepts_send_text) else ""
        self.front = package

    def resume(self, package: str) -> None:
        if self.front != package:
            self._app(package)
            self.clock.sleep(COST["resume"])
            self.ops.append(("resume", package))
            self.front = package

    def _screen(self, app: FakeApp) -> list[UiNode]:
        p = app.package
        if app.dumps_since_launch <= app.loading_dumps:
            return [UiNode(text="불러오는 중", package=p, bounds=(0, 900, 1080, 1000))]
        nodes = [UiNode(text="새 채팅", package=p, bounds=(0, 0, 1080, 120))]
        if app.sent_at is not None:
            nodes.append(UiNode(text=app.sent_question, resource_id=app.rid("message_text"), package=p,
                                bounds=(200, 300, 1060, 500)))
            elapsed = self.clock.now() - app.sent_at
            if app.delay_s is not None and elapsed >= app.delay_s:
                reply = app.answer
            elif app.delay_s is not None and elapsed >= app.delay_s * 0.3:  # streaming: grows every read
                reply = app.answer[: max(1, int(len(app.answer) * elapsed / app.delay_s))]
            else:
                reply = ""
            if reply:
                nodes.append(UiNode(text=reply, resource_id=app.rid("message_text"), package=p,
                                    bounds=(20, 520, 1000, 1400)))
        nodes += [
            UiNode(text=app.input_text, resource_id=app.rid("composer_input"), class_name="android.widget.EditText",
                   clickable=True, package=p, bounds=(20, 2100, 820, 2220)),
            UiNode(content_desc="Voice input", resource_id=app.rid("mic"), clickable=True, package=p,
                   bounds=(830, 2100, 940, 2220)),
            UiNode(content_desc="Send message", resource_id=app.rid("send_button"), clickable=True, package=p,
                   bounds=(950, 2100, 1060, 2220)),
        ]
        return nodes

    def dump(self) -> list[UiNode]:
        self.clock.sleep(COST["dump"])
        if not self.front:
            return []
        app = self.apps[self.front]
        app.dumps_since_launch += 1
        return self._screen(app)

    def tap(self, node: UiNode, package: str) -> None:
        app = self._app(package)
        if self.front != package or node.package != package:
            raise AssistantDispatchError("refused: tap outside the assistant app in front")
        self.clock.sleep(COST["tap"])
        self.ops.append(("tap", node.resource_id or node.content_desc))
        if node.resource_id == app.rid("send_button") and app.input_text:
            app.sent_question, app.input_text = app.input_text, ""
            app.sent_at = self.clock.now()
            app.sent_log.append(app.sent_question)

    def type_text(self, text: str) -> None:
        self.clock.sleep(COST["type"])
        self.ops.append(("type", self.front))
        self._app(self.front).input_text = text
