"""Redaction of phone-screen text before it reaches the model, the run log or LangSmith.

When the demo runs on a personal phone, the screen may show unrelated private content
(other events, notifications, contacts). Rule:
- keep a text only if it is a whitelisted UI label, or it is part of something our own
  actions put on the screen (event title/note, message body, demo account, parent label);
- drop everything else (only the count of dropped items is kept);
- mask phone-number-like and long digit strings in whatever is kept.
"""

from __future__ import annotations

import re

UI_LABEL_WHITELIST = frozenset({
    "저장", "Save", "SAVE", "완료", "취소", "Cancel", "캘린더", "Calendar", "일정 추가", "새 일정",
    "New event", "Add event", "캘린더 선택", "새 메시지", "New message", "New conversation", "메시지",
    "Messages", "보내기", "전송", "Send", "SMS", "문자 메시지", "Text message", "받는 사람", "To",
    "제목", "Title", "설명", "Description", "하루 종일", "All-day", "알림", "홈 화면",
})

_PHONE_LIKE = re.compile(r"(?:\+\d{1,3}[-. ]?)?\(?0?\d{2,3}\)?[-. ]?\d{3,4}[-. ]?\d{4}")
_LONG_DIGITS = re.compile(r"\d{6,}")


def mask_numbers(text: str) -> str:
    text = _PHONE_LIKE.sub("[전화번호 가림]", text)
    return _LONG_DIGITS.sub("[숫자 가림]", text)


class ScreenRedactor:
    def __init__(self) -> None:
        self.own_texts: list[str] = []

    def add_own(self, *texts: str) -> None:
        """Register text that our own (approved) actions put on the screen."""
        for t in texts:
            t = (t or "").strip()
            if t and t not in self.own_texts:
                self.own_texts.append(t)

    def _is_own(self, text: str) -> bool:
        return any(text in own for own in self.own_texts)

    def redact(self, texts: list[str]) -> tuple[list[str], int]:
        """Return (kept and masked texts, number of dropped texts)."""
        kept, dropped = [], 0
        for raw in texts:
            t = raw.strip()
            if not t:
                continue
            if t in UI_LABEL_WHITELIST or (len(t) >= 2 and self._is_own(t)):
                kept.append(mask_numbers(t))
            else:
                dropped += 1
        return kept, dropped
