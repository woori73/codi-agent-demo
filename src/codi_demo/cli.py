"""Command line: python -m codi_demo watch --events data/events/1_normal.jsonl [options]."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from .approval import AutoApprover, AutoRejecter, InteractiveApprover
from .data import DEFAULT_DATA_DIR, Workspace
from .phone import AdbPhoneDriver, FakePhoneDriver, FlakyScreenDriver, PhoneDriver
from .phone.fake import DEFAULT_DEMO_ACCOUNT, OWNER_ACCOUNT


HEADER = """코디 — LangChain판
실제 제품 「코디」(학원 원장을 위한 개인 AI 비서실장 앱)의 핵심을 LangChain deepagents 로 작게 다시 만든 판입니다:
이벤트를 감지하고 → 판단하고 → 승인을 먼저 받고 → 실행합니다. 여러 AI 비서에게 물어 종합하고, 휴대폰 비서 앱
다루는 법을 빨리 익히며, 모든 단계를 기록합니다(LangSmith). 실제 실행은 Claude 모델과 실제 휴대폰(adb)을 쓰고,
가짜 실행(--fake-model --fake-phone)은 스크립트 가짜 모델(LLM 아님)·스크립트 답·가상 휴대폰·가상 시간입니다.
데이터(학생A~E 등)는 모두 가상입니다."""


def load_dotenv(path: str | Path = ".env", environ: dict[str, str] | None = None) -> int:
    """Minimal .env loader (KEY=VALUE lines). Existing variables win. Returns how many were set."""
    environ = os.environ if environ is None else environ
    p = Path(path)
    if not p.is_file():
        return 0
    count = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in environ:
            environ[key] = value
            count += 1
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="codi_demo", description="Codi demo learning-coach agent")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("watch", help="replay input events (jsonl) through the agent")
    run.add_argument("--events", required=True, help="event file, e.g. data/events/1_normal.jsonl")
    run.add_argument("--case", default=None, help="label for the run log, state and out/ folder")
    run.add_argument("--profile", default=None, help="user profile JSON (default: data/profile.json)")
    run.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help="fake data directory")
    run.add_argument("--state", default=None, help="state store JSON (default: state/<case>.json)")
    run.add_argument("--keep-state", action="store_true", help="continue from the existing state instead of a fresh one")
    run.add_argument("--out-dir", default=None, help="where plans are written (default: out/<case>)")
    run.add_argument("--fake-model", action="store_true", help="scripted fake model, no API key (not an LLM)")
    run.add_argument("--fake-phone", action="store_true", help="in-memory phone, no device")
    group = run.add_mutually_exclusive_group()
    group.add_argument("--auto-approve", action="store_true", help="approve every phone action")
    group.add_argument("--auto-reject", metavar="REASON", help="reject every phone action with this 보류 사유")
    run.add_argument("--allow-real-device", action="store_true",
                     help="allow a non-emulator phone (also needs CODI_DEMO_DEVICE_SERIAL=<serial>)")
    run.add_argument("--inject-empty-first-read", action="store_true",
                     help="fault injection: the first screen read returns nothing (retry demo)")
    run.add_argument("--model", default=None, help="Claude model id (default: CODI_MODEL or claude-sonnet-5-5)")
    run.add_argument("--runs-dir", default="runs", help="where run logs are written")
    run.add_argument("--assistants-config", default=None,
                     help="assistant list (default data/assistants.json + git-ignored data/assistants.local.json)")
    run.add_argument("--howto-memory", default="state/howto_memory.json",
                     help="learned how-to memory for assistant apps (kept across runs)")
    run.add_argument("--reset-howto", action="store_true", help="forget learned how-to before this run")
    run.add_argument("--panel", action="store_true",
                     help="write a live panel out/<case>/panel.html (open it in a browser; refreshes every second)")
    return parser


def make_phone(args: argparse.Namespace) -> PhoneDriver:
    if args.fake_phone:
        # Fake mode must work whatever .env says: if a demo account is configured for the real
        # phone, the fake phone simply carries that account in its calendar list too.
        account = os.environ.get("CODI_DEMO_CALENDAR_ACCOUNT") or DEFAULT_DEMO_ACCOUNT
        phone: PhoneDriver = FakePhoneDriver(demo_account=account, accounts_on_phone=(OWNER_ACCOUNT, account))
    else:
        phone = AdbPhoneDriver(allow_real_device=args.allow_real_device)
    if args.inject_empty_first_read:
        phone = FlakyScreenDriver(phone, empty_reads=1)
    return phone


def make_approver(args: argparse.Namespace) -> Any:
    if args.auto_approve:
        return AutoApprover()
    if args.auto_reject is not None:
        return AutoRejecter(args.auto_reject)
    return InteractiveApprover()


def cmd_watch(args: argparse.Namespace) -> int:
    from .agent import build_agent, langsmith_meta, load_events, make_model, replay  # heavy imports only when running
    from .fake_model import ScriptedDemoChatModel
    from .state import StateStore
    from .tools import DemoContext
    from .trace import RunTrace

    case = args.case or Path(args.events).stem
    approval_mode = ("auto-approve" if args.auto_approve else
                     "auto-reject" if args.auto_reject is not None else "interactive")
    events = load_events(args.events)
    workspace = Workspace.load(args.data_dir, args.profile)
    state = StateStore(args.state or Path("state") / f"{case}.json")
    if not args.keep_state:
        state.reset()
    model = ScriptedDemoChatModel() if args.fake_model else make_model(args.model)
    phone = make_phone(args)
    model_name = "scripted-fake-model (NOT an LLM)" if args.fake_model else getattr(model, "model", "?")
    trace = RunTrace(case, {"events_file": Path(args.events).as_posix(), "events": events,
                            "profile_file": Path(args.profile).name if args.profile else "profile.json"})
    trace.meta.update({
        "model": model_name,
        "phone_backend": phone.name,
        "approval_mode": approval_mode,
        "fault_injection": "first_screen_read_empty" if args.inject_empty_first_read else None,
        **langsmith_meta(),
    })
    from .assistants import build_runtime

    inner = getattr(phone, "inner", phone)  # the assistants share the same (already checked) adb driver
    runtime = build_runtime(args.assistants_config, fake_answers=args.fake_model, fake_phone=args.fake_phone,
                            adb_driver=None if args.fake_phone else inner, memory_path=args.howto_memory,
                            synth_model=None if args.fake_model else model)
    if args.reset_howto:
        runtime.memory.reset()
    trace.meta.update({"assistants_config": runtime.config.sources, "howto_memory": Path(args.howto_memory).name,
                       "assistants_time": "virtual (fake run)" if runtime.virtual_time else "real"})
    ctx = DemoContext(workspace, phone, trace, state, Path(args.out_dir or Path("out") / case), assistants=runtime)
    agent = build_agent(model, ctx)
    print(HEADER)
    print(f"모드: {'가짜 실행 · 가상 시간' if args.fake_model else '실제 실행'} · 케이스 {case}\n")
    approver = make_approver(args)
    live = None
    if args.panel:
        from .live_panel import LivePanel, PanelApprover

        mode = ("가짜 실행 · 가상 시간 (스크립트 답)" if args.fake_model and args.fake_phone
                else "가짜 모델 (LLM 아님)" if args.fake_model else "실제 실행")
        live = LivePanel(ctx.out_dir, case, mode, langsmith=trace.meta)
        trace.listeners.append(live.on_trace_event)
        runtime.observer = live.on_assistants
        approver = PanelApprover(approver, live)
        print(f"라이브 패널: {live.html_path.resolve()}  (브라우저로 열면 1초마다 갱신)\n")
    exit_code = 0
    try:
        replay(agent, ctx, events, approver)
        print("\n" + trace.final_report)
    except KeyboardInterrupt:
        trace.error = "interrupted by user"
        exit_code = 130
    except Exception as exc:
        trace.error = f"{type(exc).__name__}: {exc}"
        print(f"run failed: {trace.error}", file=sys.stderr)
        exit_code = 1
    if live is not None:
        live.finish(trace.error)
    path = trace.write(args.runs_dir)
    print(f"\nrun log: {path}\nplans: {ctx.out_dir}")
    return exit_code


def safe_console(stream: Any) -> None:
    """Keep a non-UTF-8 console (e.g. Windows cp949) from crashing on symbols like an em dash."""
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(errors="replace")


def main(argv: list[str] | None = None) -> int:
    safe_console(sys.stdout)
    safe_console(sys.stderr)
    load_dotenv()
    args = build_parser().parse_args(argv)
    if args.command == "watch":
        return cmd_watch(args)
    return 2
