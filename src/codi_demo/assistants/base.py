"""Common types for asking several AI assistants one question.

A backend has two steps so a phone with a single foreground screen can serve several apps:
`dispatch(question)` sends the question and returns without waiting for the reply, and
`poll()` returns the reply once it is complete (or None while it is still coming).
"""

from __future__ import annotations

import json
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..data import DEFAULT_DATA_DIR

BACKENDS = ("api_claude", "phone_app", "fake")
LAUNCH_METHODS = ("send_intent", "deep_link", "launch_and_type")

# Packages of messaging / social apps: a question must never be handed to a person.
MESSAGING_PACKAGES = frozenset({
    "com.google.android.apps.messaging", "com.samsung.android.messaging", "com.android.mms",
    "com.kakao.talk", "com.whatsapp", "org.telegram.messenger", "com.facebook.orca",
    "jp.naver.line.android", "com.discord", "com.Slack", "com.google.android.gm",
    "com.samsung.android.email.provider", "com.microsoft.teams", "com.instagram.android",
})


class Clock(ABC):
    @abstractmethod
    def now(self) -> float: ...

    @abstractmethod
    def sleep(self, seconds: float) -> None: ...


class RealClock(Clock):
    def now(self) -> float:
        return time.monotonic()

    def sleep(self, seconds: float) -> None:
        time.sleep(max(0.0, seconds))


class VirtualClock(Clock):
    """Simulated time for fake runs and tests: sleeping only moves the clock forward."""

    def __init__(self, start: float = 0.0) -> None:
        self._t = start
        self._lock = threading.Lock()

    def now(self) -> float:
        return self._t

    def sleep(self, seconds: float) -> None:
        with self._lock:
            self._t += max(0.0, seconds)


@dataclass(frozen=True)
class Reply:
    text: str
    at: float | None = None  # clock time the reply was complete, if the backend knows it


class AssistantDispatchError(RuntimeError):
    """The question could not be handed to this assistant (nothing else is affected)."""


@dataclass
class AssistantSpec:
    id: str
    label: str
    backend: str
    package: str = ""
    launch: dict[str, Any] = field(default_factory=dict)  # {"method": ..., "deep_link": ".../{q}"}
    category: str = ""
    enabled: bool = True
    model: str | None = None
    selectors: dict[str, Any] = field(default_factory=dict)  # optional seed locators
    verified: bool = False
    note: str = ""

    @property
    def launch_method(self) -> str:
        return self.launch.get("method", "send_intent")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AssistantSpec":
        known = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        if "name" in d and "label" not in d:  # "display name" accepted as an alias
            known["label"] = d["name"]
        spec = cls(**{"label": d.get("id", ""), **known})
        spec.validate()
        return spec

    def validate(self) -> None:
        if not self.id or self.backend not in BACKENDS:
            raise ValueError(f"assistant {self.id!r}: backend must be one of {BACKENDS}")
        if self.backend == "phone_app":
            if not self.package:
                raise ValueError(f"assistant {self.id!r}: phone_app needs a package name")
            if self.package in MESSAGING_PACKAGES:
                raise ValueError(f"assistant {self.id!r}: {self.package} is a messaging app; "
                                 "questions go only to AI assistant apps, never to people")
            if self.launch_method not in LAUNCH_METHODS:
                raise ValueError(f"assistant {self.id!r}: launch.method must be one of {LAUNCH_METHODS}")


@dataclass
class AssistantsConfig:
    assistants: list[AssistantSpec]
    fake: dict[str, dict[str, Any]] = field(default_factory=dict)
    defaults: dict[str, Any] = field(default_factory=dict)
    sources: list[str] = field(default_factory=list)

    def by_id(self, aid: str) -> AssistantSpec:
        for a in self.assistants:
            if a.id == aid:
                return a
        raise KeyError(f"unknown assistant id: {aid}")

    def enabled(self) -> list[AssistantSpec]:
        return [a for a in self.assistants if a.enabled]

    def resolve(self, ids: list[str] | None) -> list[AssistantSpec]:
        """The assistants a question goes to: the given ids (must exist) or every enabled one."""
        if not ids:
            return self.enabled()
        return [self.by_id(i) for i in ids]

    def allowed_packages(self) -> frozenset[str]:
        return frozenset(a.package for a in self.assistants if a.backend == "phone_app")


DEFAULT_CONFIG = DEFAULT_DATA_DIR / "assistants.json"


def local_config_path(path: str | Path) -> Path:
    """`data/assistants.json` -> `data/assistants.local.json` (git-ignored, laptop only)."""
    p = Path(path)
    return p.with_name(p.stem + ".local" + p.suffix)


def merge_config(base: dict[str, Any], local: dict[str, Any]) -> dict[str, Any]:
    """Overlay the local file on the default one.

    Assistants are matched by `id`: a local entry with an existing id overrides only the fields
    it gives; a new id is appended. `fake` and `defaults` are merged key by key.
    """
    merged = json.loads(json.dumps(base))
    items = merged.setdefault("assistants", [])
    for entry in local.get("assistants", []):
        cur = next((a for a in items if a.get("id") == entry.get("id")), None)
        if cur is None:
            items.append(dict(entry))
        else:
            cur.update(entry)
    for key in ("fake", "defaults"):
        if key in local:
            merged.setdefault(key, {})
            for k, v in local[key].items():
                if isinstance(v, dict) and isinstance(merged[key].get(k), dict):
                    merged[key][k] = {**merged[key][k], **v}
                else:
                    merged[key][k] = v
    return merged


def load_config(path: str | Path = DEFAULT_CONFIG) -> AssistantsConfig:
    """Load data/assistants.json and, if present, the git-ignored data/assistants.local.json over it."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    sources = [p.name]
    local = local_config_path(p)
    if local.is_file():
        raw = merge_config(raw, json.loads(local.read_text(encoding="utf-8")))
        sources.append(local.name)
    specs = [AssistantSpec.from_dict(a) for a in raw.get("assistants", [])]
    ids = [s.id for s in specs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate assistant ids in the config")
    return AssistantsConfig(specs, raw.get("fake", {}), raw.get("defaults", {}), sources)


class AssistantBackend(ABC):
    def __init__(self, spec: AssistantSpec) -> None:
        self.spec = spec
        self.dispatched_at: float | None = None
        self.timing: dict[str, Any] = {}  # how the dispatch went (mode, seconds) for the timing table

    @property
    def id(self) -> str:
        return self.spec.id

    @property
    def label(self) -> str:
        return self.spec.label

    @abstractmethod
    def dispatch(self, question: str) -> None:
        """Hand the question over and return at once (do not wait for the reply)."""

    @abstractmethod
    def poll(self) -> Reply | None:
        """The complete reply, or None while it is not there yet."""

    def close(self) -> None:
        """Stop waiting (called when the panel ends)."""
