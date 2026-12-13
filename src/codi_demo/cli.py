"""Command line: python -m codi_demo run --date 2026-12-18 [options]."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any

from .approval import AutoApprover, AutoRejecter, InteractiveApprover
from .data import DEFAULT_DATA_PATH, Dataset
from .phone import AdbPhoneDriver, FakePhoneDriver, FlakyScreenDriver, PhoneDriver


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
    parser = argparse.ArgumentParser(prog="codi_demo", description="Codi demo personal agent")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run the absence -> make-up class flow for one date")
    run.add_argument("--date", required=True, help="attendance date, YYYY-MM-DD")
    run.add_argument("--case", default=None, help="label used in the run log file name")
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
    run.add_argument("--data", default=str(DEFAULT_DATA_PATH), help="attendance JSON")
    run.add_argument("--runs-dir", default="runs", help="where run logs are written")
    return parser


def make_phone(args: argparse.Namespace) -> PhoneDriver:
    if args.fake_phone:
        account = os.environ.get("CODI_DEMO_CALENDAR_ACCOUNT") or None
        phone: PhoneDriver = FakePhoneDriver(**({"demo_account": account} if account else {}))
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


def cmd_run(args: argparse.Namespace) -> int:
    from .agent import build_agent, make_model, run_agent  # heavy imports only when running
    from .fake_model import ScriptedDemoChatModel
    from .tools import DemoContext
    from .trace import RunTrace

    case = args.case or args.date
    approval_mode = ("auto-approve" if args.auto_approve else
                     "auto-reject" if args.auto_reject is not None else "interactive")
    model = ScriptedDemoChatModel() if args.fake_model else make_model(args.model)
    phone = make_phone(args)
    model_name = "scripted-fake-model (NOT an LLM)" if args.fake_model else getattr(model, "model", "?")
    trace = RunTrace(case, {"date": args.date, "data_file": Path(args.data).name})
    trace.meta.update({
        "model": model_name,
        "phone_backend": phone.name,
        "approval_mode": approval_mode,
        "fault_injection": "first_screen_read_empty" if args.inject_empty_first_read else None,
        "langsmith_tracing": os.environ.get("LANGSMITH_TRACING", "").lower() == "true"
        and bool(os.environ.get("LANGSMITH_API_KEY")),
    })
    ctx = DemoContext(Dataset.load(args.data), phone, trace)
    agent = build_agent(model, ctx)
    exit_code = 0
    try:
        outcome = run_agent(agent, args.date, make_approver(args), trace)
        print("\n" + outcome.final_report)
    except KeyboardInterrupt:
        trace.error = "interrupted by user"
        exit_code = 130
    except Exception as exc:
        trace.error = f"{type(exc).__name__}: {exc}"
        print(f"run failed: {trace.error}", file=sys.stderr)
        exit_code = 1
    path = trace.write(args.runs_dir)
    print(f"\nrun log: {path}")
    return exit_code


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    return 2
