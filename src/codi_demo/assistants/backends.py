"""Backends that need no phone: scripted fake answers and a real Claude API call."""

from __future__ import annotations

import os
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable

from .base import AssistantBackend, AssistantSpec, Clock, Reply

ANSWER_STYLE = ("다음 질문에 한국어로 5줄 이내, 결론부터 답해 주세요. 선택지가 있으면 어느 쪽인지 "
                "먼저 밝히고 이유를 짧게 적어 주세요.")


class ScriptedAssistant(AssistantBackend):
    """Fake assistant: answers `answer` after `delay_s` seconds of (virtual or real) time.

    `delay_s=None` never answers (to try the 3-minute cap)."""

    def __init__(self, spec: AssistantSpec, clock: Clock, answer: str, delay_s: float | None,
                 on_dispatch: Callable[[str, str], None] | None = None) -> None:
        super().__init__(spec)
        self.clock = clock
        self.answer = answer
        self.delay_s = delay_s
        self.on_dispatch = on_dispatch
        self.questions: list[str] = []

    def dispatch(self, question: str) -> None:
        self.questions.append(question)
        if self.on_dispatch:
            self.on_dispatch(self.id, question)
        self.dispatched_at = self.clock.now()
        self.timing = {"mode": "scripted", "dispatch_s": 0.0}

    def poll(self) -> Reply | None:
        if self.dispatched_at is None or self.delay_s is None:
            return None
        ready = self.dispatched_at + self.delay_s
        return Reply(self.answer, at=ready) if self.clock.now() >= ready else None


class ApiClaudeBackend(AssistantBackend):
    """Real Claude call through langchain-anthropic, in a background thread (runs in parallel
    with the phone apps). ANTHROPIC_API_KEY comes from the environment."""

    def __init__(self, spec: AssistantSpec, clock: Clock, model: Any = None) -> None:
        super().__init__(spec)
        self.clock = clock
        self._model = model
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"ask-{spec.id}")
        self._future: Future | None = None
        self._done_at: float | None = None

    def _make_model(self) -> Any:
        if self._model is not None:
            return self._model
        from langchain_anthropic import ChatAnthropic

        name = self.spec.model or os.environ.get("CODI_ASSISTANT_MODEL") or os.environ.get("CODI_MODEL") \
            or "claude-sonnet-5-5"
        return ChatAnthropic(model=name, max_tokens=1024)

    def _call(self, question: str) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage

        from ..trace import message_text

        msg = self._make_model().invoke([SystemMessage(ANSWER_STYLE), HumanMessage(question)])
        self._done_at = self.clock.now()
        return message_text(msg.content).strip()

    def dispatch(self, question: str) -> None:
        self.dispatched_at = self.clock.now()
        self._future = self._pool.submit(self._call, question)
        self.timing = {"mode": "api", "dispatch_s": 0.0}

    def poll(self) -> Reply | None:
        if self._future is None or not self._future.done():
            return None
        try:
            return Reply(self._future.result() or "(빈 답)", at=self._done_at)
        except Exception as exc:  # an API error is shown as this assistant's answer, not a crash
            return Reply(f"(API 오류: {type(exc).__name__})", at=self._done_at)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
