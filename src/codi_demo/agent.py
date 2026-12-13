"""Deep Agent assembly, the approval loop and the event replay."""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from typing import Any

from deepagents import create_deep_agent
from langchain.agents.middleware import AgentMiddleware, TodoListMiddleware
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from .approval import Approver
from .tools import APPROVAL_TOOLS, DemoContext, build_tools, build_writer_tools
from .trace import RunTrace, message_text

DEFAULT_MODEL = "claude-sonnet-5-5"

SYSTEM_PROMPT = """당신은 학원 강사의 학습 코치 에이전트 「Codi demo」입니다. 모든 학생·데이터는 가상입니다.

목표: 학교 시험 전에 학생마다 약한 개념을 바로잡는다. 시키지 않아도 새 이벤트를 보고 할 일이 있는지
알아채고, 있으면 선생님이 바로 쓸 수 있는 다음 단계를 준비한다. 개입할 이유가 없으면 아무것도 하지 않는
것이 정답이다 (조용히 기록만 남긴다).

입력: 이벤트 하나(<event>)와 사용자 프로필(<profile>: 목표, 학생별 설명 방식 선호 순서, 복습 문제 수 상한,
수업하지 않는 요일, 학부모 연락 기준).

스스로 판단할 것 (정해진 규칙표가 아니라 근거를 보고):
- 이 이벤트가 새 정보인가. 같은 채점지가 다시 왔거나, 이미 처리했거나 해결된 일이면 개입하지 않는다.
- 틀린 문항마다 한 번의 실수(계산·표기)인지 개념의 빈틈인지. 이미 해결된 개념의 단순 실수에는 수업을
  잡지 않는다 (가벼운 메모 정도).
- 복습했던 개념을 다시 개념 오해로 틀렸다면, 난이도만 바꾸지 말고 설명 방법을 바꾼다. 이미 써 본 방식과
  그 결과, 학생 선호 순서를 근거로 고르고 왜 바꾸는지 적는다.
- 시험이 가까운 과목·학생이 먼저다. 시험 날짜가 바뀌면 이미 잡은 복습 시간이 아직 의미 있는지(시험 전인지,
  소화할 시간이 있는지) 다시 보고, 필요하면 새 시간을 제안하고 옛 일정 삭제를 제안한다.
- 채점 정정으로 제안의 근거가 사라지면 제안을 철회하고, 이미 휴대폰 캘린더에 넣었다면 삭제를 제안한다.
- 선생님이 보류(거절)한 제안은 새 정보 없이 다시 제안하지 않는다. 보류 사유를 존중한다.
- 학부모 연락은 프로필의 연락 기준에 맞을 때만 준비한다.

일하는 방법:
1. 먼저 읽기 도구로 확인한다: get_previous_state(이미 한 일), read_graded_sheet, get_learning_history,
   read_calendar. 이벤트에 필요한 것만 읽는다.
2. 개입하기로 했으면 write_todos로 계획을 적는다 (추적용). 개입하지 않으면 계획도 만들지 않는다.
3. 복습 워크시트 초안은 하위 에이전트 worksheet-writer에게 task로 맡긴다. description에는 JSON brief
   (student, concepts, style, why_style, max_problems, evidence)만 넣는다. 전화번호 등 개인정보는 넣지 않는다.
   무엇을 할지는 당신이 정한다. 하위 에이전트는 초안만 쓴다.
4. write_review_plan(kind="plan")으로 선생님 문서를 저장한다: 대상/목표, 판단 요약(개념별 오답 유형·반복 여부),
   고른 설명 방식과 바꾼 이유, 제안 시간과 시험까지 남은 날, 워크시트, 근거(채점지 문항 번호·기록 줄).
   철회할 때는 kind="withdrawal"로 짧은 철회 메모를 남긴다.
5. record_decision으로 판단을 남긴다. 아무것도 하지 않을 때도 no_action으로 남기고, 채점지에 대한 판단이면
   sheet_file을 넣는다. propose는 proposal_id를 돌려준다.
6. 복습 시간은 read_calendar의 session_slots 가운데 선생님 바쁜 시간(owner_busy)·이미 잡은 codi_sessions·
   프로필의 수업하지 않는 요일을 피하고 시험 전인 시간으로 고른다. add_calendar_event 뒤 read_phone_screen으로
   확인한다 (비어 있으면 최대 3번 다시 읽기).
7. 휴대폰 작업(add_calendar_event, remove_calendar_event, prepare_message)은 모두 선생님 승인을 거친다.
   거절되면 같은 작업을 다시 시도하지 말고 보류 사유를 보고한다. 문자는 작성 화면까지만 열고 보내지 않는다.
   메시지를 발송하는 도구는 없다. 도구가 저장하지 않고 멈췄다고 하면 재시도하지 말고 보고한다.
8. 마지막에 한국어로 짧게 보고한다: 개입 여부와 이유, 한 일, 보류한 일과 사유, 만든 문서 경로.
   할 일이 없으면 「개입 없음: <이유>」 한 줄이면 충분하다.
"""

WRITER_PROMPT = """당신은 worksheet-writer입니다. JSON brief 하나를 받아 복습 워크시트 초안(마크다운)만 씁니다.
- get_problem_bank(concept)로 개념별 문제와 설명 메모를 읽는다.
- brief의 style(그림/예시/단계별)로 개념 설명을 쓰고, 문제는 max_problems 이하로 고른다.
- 형식: "### 개념 설명 (<style>)", "### 문제" (번호, 문제, 개념), "### 정답". 판단·일정·연락은 하지 않는다.
"""

EVENT_PROMPT = """<event>{event}</event>
<profile>{profile}</profile>
지금 시각: {at}. 이 이벤트를 보고 개입할 이유가 있는지 판단하고, 있으면 다음 단계를 준비해 줘."""


def _approval_description(tool_call: dict[str, Any], state: Any, runtime: Any) -> str:
    return (f"휴대폰 작업 승인 필요: {tool_call['name']}\n"
            f"{json.dumps(tool_call['args'], ensure_ascii=False, indent=2)}")


class TraceMiddleware(AgentMiddleware):
    """Puts the built-in Deep Agents steps (write_todos plan, task delegation) into the run log."""

    def __init__(self, trace: RunTrace) -> None:
        super().__init__()
        self.trace = trace

    @property
    def name(self) -> str:
        return "CodiTraceMiddleware"

    def wrap_tool_call(self, request: Any, handler: Any) -> Any:
        result = handler(request)
        call = request.tool_call
        if call["name"] == "write_todos":
            self.trace.record_plan(call["args"].get("todos"))
        elif call["name"] == "task":
            msgs = result.update.get("messages", []) if isinstance(result, Command) else [result]
            text = next((message_text(m.content) for m in msgs if isinstance(m, ToolMessage)), "")
            self.trace.record_subagent(call["args"].get("subagent_type", ""), call["args"].get("description", ""), text)
        return result


def make_model(model_name: str | None = None) -> BaseChatModel:
    """Claude via langchain-anthropic. Reads ANTHROPIC_API_KEY from the environment."""
    from langchain_anthropic import ChatAnthropic

    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set. Put it in .env or the environment, "
                         "or use --fake-model to try the demo without a key.")
    return ChatAnthropic(model=model_name or os.environ.get("CODI_MODEL") or DEFAULT_MODEL, max_tokens=8192)


def build_agent(model: BaseChatModel, ctx: DemoContext, checkpointer: Any = None):
    """create_deep_agent with our tools, the write_todos planner, one subagent and approval gates.

    deepagents adds AnthropicPromptCachingMiddleware automatically, so the system prompt and
    tool definitions are cached when the model is Claude.
    """
    interrupt_on = {
        name: {"allowed_decisions": ["approve", "reject"], "description": _approval_description}
        for name in APPROVAL_TOOLS
    }
    writer = {
        "name": "worksheet-writer",
        "description": ("Drafts a review worksheet (markdown) for one student from a JSON brief "
                        "(concepts, explanation style, why that style, max problems, evidence). "
                        "Only drafts; makes no decisions and has no phone tools."),
        "system_prompt": WRITER_PROMPT,
        "tools": build_writer_tools(ctx),
    }
    return create_deep_agent(
        model=model,
        tools=build_tools(ctx),
        system_prompt=SYSTEM_PROMPT,
        middleware=[TodoListMiddleware(), TraceMiddleware(ctx.trace)],
        subagents=[writer],
        interrupt_on=interrupt_on,
        checkpointer=checkpointer or InMemorySaver(),
        name="codi-demo",
    )


@dataclass
class RunOutcome:
    final_report: str
    interrupts_handled: int


def _on_reject(ctx: DemoContext, tool: str, args: dict[str, Any], reason: str) -> None:
    """A rejection is a hold: remember it so the agent does not re-propose without new info."""
    pid = args.get("proposal_id")
    if not pid and args.get("event_id"):
        try:
            pid = ctx.state.find_event(args["event_id"])[0]["id"]
        except KeyError:
            pid = None
    if pid:
        try:
            ctx.state.hold(pid, tool, reason)
        except KeyError:
            pass


def run_event(agent: Any, ctx: DemoContext, event: dict[str, Any], approver: Approver,
              max_interrupts: int = 20) -> RunOutcome:
    """Handle one input event on a fresh thread. Memory across events lives in the state store."""
    trace = ctx.trace
    thread_id = f"codi-demo-{trace.case}-{trace.trigger}-{uuid.uuid4().hex[:8]}"
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": 120,
        "run_name": f"codi-demo:{trace.case}:{event.get('type')}",
        "tags": ["codi-demo", trace.case, str(event.get("type"))],
        "metadata": {"case": trace.case, "event": event},
    }
    prompt = EVENT_PROMPT.format(event=json.dumps(event, ensure_ascii=False),
                                 profile=json.dumps(ctx.workspace.profile, ensure_ascii=False), at=ctx.now)
    payload: Any = {"messages": [{"role": "user", "content": prompt}]}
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
                if not d.approved:
                    _on_reject(ctx, req["name"], req["args"], d.reason)
                decisions.append(d.to_hitl())
            answers[intr.id] = {"decisions": decisions}
        resume = next(iter(answers.values())) if len(answers) == 1 else answers
        payload = Command(resume=resume)

    state = out.value if hasattr(out, "value") else out
    messages = state["messages"]
    trace.add_messages(messages)
    final = next((message_text(m.content) for m in reversed(messages)
                  if isinstance(m, AIMessage) and not m.tool_calls and message_text(m.content)), "")
    return RunOutcome(final, handled)


def langsmith_meta(environ: Any = None) -> dict[str, Any]:
    """LangSmith is switched on by environment variables alone (LangChain reads them); record it."""
    env = os.environ if environ is None else environ
    return {"langsmith_tracing": env.get("LANGSMITH_TRACING", "").lower() == "true"
            and bool(env.get("LANGSMITH_API_KEY")),
            "langsmith_project": env.get("LANGSMITH_PROJECT") or None}


def apply_world_change(ctx: DemoContext, event: dict[str, Any]) -> None:
    """What the event changes in the world before the agent looks at it (replayed locally)."""
    if event.get("type") == "regrade_corrected":
        ctx.state.add_regrade(event["file"], int(event["no"]), bool(event.get("now_correct", True)),
                              event.get("note", ""), event["at"])
    elif event.get("type") in ("exam_date_changed", "exam_date_announced"):
        ctx.state.set_exam(event["subject"], event["new_date"], event.get("note", ""), event["at"])


def replay(agent: Any, ctx: DemoContext, events: list[dict[str, Any]], approver: Approver) -> list[RunOutcome]:
    outcomes = []
    for event in events:
        ctx.now = event["at"]
        apply_world_change(ctx, event)
        ctx.trace.begin_trigger(event)
        outcome = run_event(agent, ctx, event, approver)
        ctx.trace.end_trigger(outcome.final_report)
        outcomes.append(outcome)
    ctx.trace.final_report = "\n\n".join(
        f"### 이벤트 {i}: {e['type']} ({e['at']})\n{o.final_report}" for i, (e, o) in enumerate(zip(events, outcomes), 1))
    return outcomes


def load_events(path: str) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
