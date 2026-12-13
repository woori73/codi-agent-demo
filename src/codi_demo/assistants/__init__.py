"""Ask several personal AI assistants one question (API + phone apps), show answers in arrival
order, then a 종합의견; learn how to drive each phone app so later runs are faster."""

from .base import (
    AssistantBackend,
    AssistantDispatchError,
    AssistantsConfig,
    AssistantSpec,
    RealClock,
    Reply,
    VirtualClock,
    load_config,
    merge_config,
)
from .howto import HowtoMemory
from .panel import PanelRuntime, adoption, ask_panel, build_runtime, run_panel

__all__ = [
    "AssistantBackend", "AssistantDispatchError", "AssistantSpec", "AssistantsConfig", "HowtoMemory",
    "PanelRuntime", "RealClock", "Reply", "VirtualClock", "adoption", "ask_panel", "build_runtime",
    "load_config", "merge_config", "run_panel",
]
