"""Deep Agent assembly and the approval loop."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from typing import Any

from deepagents import create_deep_agent
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .approval import Approver
from .tools import APPROVAL_TOOLS, DemoContext, build_tools
from .trace import RunTrace, message_text

DEFAULT_MODEL = "claude-sonnet-5-5"

SYSTEM_PROMPT = """당신은 학원 원장의 개인 비서 에이전트 「Codi demo」입니다. 모든 데이터는 가상입니다.

할 일 (주어진 날짜 하나에 대해):
1. check_absences로 결석생을 확인한다.
2. 결석생마다 보강이 필요한지 판단하고 record_decision으로 (필요 여부, 이유)를 남긴다.
   판단 기준 예: 시험 대비처럼 중요한 수업을 놓쳤고 아직 보충하지 않았으면 보강 필요.
   이미 보충했거나 진도·시험에 영향 없는 시간이었다면 보강 불필요. 사유가 정당한 결석인지도 고려한다.
3. 보강이 필요한 학생마다:
   a. 반의 makeup_slots 중 하나로 add_calendar_event를 호출한다 (제목 예: "보강: 학생A (반 이름)",
      note에 결석일·놓친 수업). 이 도구는 원장 승인을 거친다.
   b. 저장 후 read_phone_screen으로 결과를 확인한다. 화면이 비어 있으면 최대 3번까지 다시 읽는다.
   c. prepare_message로 해당 parent_label에게 보강 안내 문자를 준비한다 (정중하고 짧게, 날짜·시간 포함).
      이 도구는 원장 승인을 거치며, 작성 화면만 열고 보내기 직전에 멈춘다.
   d. read_phone_screen으로 작성 화면을 확인한다.
   원장이 일정 추가를 거절(보류)하면 그 학생의 문자도 준비하지 않고, 보류 사유를 그대로 기록한다.
   거절된 도구 호출은 다시 시도하지 않는다. 도구가 저장하지 않고 멈췄다고 하면 재시도하지 말고 보고한다.
4. 마지막으로 한국어 보고서를 쓴다: 한 일 / 보류한 일과 보류 사유 / 보강 불필요로 판단한 학생과 이유.
   문자는 발송하지 않았고 원장이 직접 보내야 한다는 점을 밝힌다.

메시지를 발송하는 도구는 없다. 파일 도구나 하위 에이전트는 이 작업에 필요 없다.
"""

USER_PROMPT = "{date} 출결을 확인하고, 결석생 보강이 필요한지 판단해서 처리해 줘."


def _approval_description(tool_call: dict[str, Any], state: Any, runtime: Any) -> str:
    return (f"휴대폰 쓰기 작업 승인 필요: {tool_call['name']}\n"
            f"{json.dumps(tool_call['args'], ensure_ascii=False, indent=2)}")


def make_model(model_name: str | None = None) -> BaseChatModel:
    """Claude via langchain-anthropic. Reads ANTHROPIC_API_KEY from the environment."""
    from langchain_anthropic import ChatAnthropic

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set. Put it in .env or the environment, "
                         "or use --fake-model to try the demo without a key.")
    return ChatAnthropic(model=model_name or os.environ.get("CODI_MODEL") or DEFAULT_MODEL, max_tokens=8192)


def build_agent(model: BaseChatModel, ctx: DemoContext, checkpointer: Any = None):
    """create_deep_agent with our tools; phone writes pause for human approval (interrupt_on).

    deepagents adds AnthropicPromptCachingMiddleware automatically, so the system prompt and
    tool definitions are cached when the model is Claude.
    """
    interrupt_on = {
        name: {"allowed_decisions": ["approve", "reject"], "description": _approval_description}
        for name in APPROVAL_TOOLS
    }
    return create_deep_agent(
        model=model,
        tools=build_tools(ctx),
        system_prompt=SYSTEM_PROMPT,
        interrupt_on=interrupt_on,
        checkpointer=checkpointer or InMemorySaver(),
        name="codi-demo",
    )


@dataclass
class RunOutcome:
    final_report: str
    interrupts_handled: int


def run_agent(agent: Any, date: str, approver: Approver, trace: RunTrace,
              max_interrupts: int = 20) -> RunOutcome:
    thread_id = f"codi-demo-{trace.case}-{uuid.uuid4().hex[:8]}"
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 80,
        "run_name": f"codi-demo:{trace.case}",
        "tags": ["codi-demo", trace.case],
        "metadata": {"case": trace.case, "date": date},
    }
    trace.meta["thread_id"] = thread_id
    payload: Any = {"messages": [{"role": "user", "content": USER_PROMPT.format(date=date)}]}
    handled = 0
    while True:
        out = agent.invoke(payload, config, version="v2")
        interrupts = list(getattr(out, "interrupts", ()) or ())
        if not interrupts:
            break
        handled += 1
        if handled > max_interrupts:
            raise RuntimeError("too many approval requests; stopping")
        answers: dict[str, Any] = {}
        for intr in interrupts:
            decisions = []
            for req in intr.value["action_requests"]:
                d = approver.decide(req["name"], req["args"], req.get("description", ""))
                trace.record_approval(req["name"], req["args"], d.approved, d.reason)
                decisions.append(d.to_hitl())
            answers[intr.id] = {"decisions": decisions}
        resume = next(iter(answers.values())) if len(answers) == 1 else answers
        payload = Command(resume=resume)

    state = out.value if hasattr(out, "value") else out
    messages = state["messages"]
    trace.set_messages(messages)
    final = next((message_text(m.content) for m in reversed(messages)
                  if isinstance(m, AIMessage) and not m.tool_calls and message_text(m.content)), "")
    trace.final_report = final
    return RunOutcome(final, handled)
