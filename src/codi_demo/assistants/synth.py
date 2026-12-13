"""종합의견: one opinion built from the assistants' answers, in the order
결론 -> 공통 -> 차이 -> 추천 -> 근거, citing which assistant said what.

ModelSynthesizer asks Claude (real runs). RuleSynthesizer is a fixed keyword rule for fake runs
and tests (NOT an LLM)."""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

OPTION_TOKEN = re.compile(r"([A-Z])\s*안")
MIXED_TOKEN = re.compile(r"혼합|둘 다|섞|병행|A\s*\+\s*B|both", re.IGNORECASE)
SECTIONS = ("conclusion", "common", "differences", "recommendation", "evidence")


class Synthesizer(Protocol):
    name: str

    def synthesize(self, question: str, options: dict[str, str], answers: list[dict[str, Any]],
                   context: str = "") -> dict[str, Any]: ...


def stance_of(text: str, options: dict[str, str]) -> str:
    """Which option an answer picks: an option key, 'mixed', or '' when unclear.
    Answers are asked to lead with their conclusion, so the first line decides."""
    head = (text.strip().splitlines() or [""])[0]
    if MIXED_TOKEN.search(head):
        return "mixed"
    for m in OPTION_TOKEN.finditer(head):
        if m.group(1) in options:
            return m.group(1)
    return ""


def _short(text: str, n: int = 80) -> str:
    one = " ".join(text.split())
    return one if len(one) <= n else one[: n - 1] + "…"


class RuleSynthesizer:
    name = "rule (스크립트 종합, LLM 아님)"

    def synthesize(self, question, options, answers, context=""):
        stances = {a["id"]: stance_of(a["text"], options) for a in answers}
        votes: dict[str, list[str]] = {}
        for a in answers:
            votes.setdefault(stances[a["id"]] or "unclear", []).append(a["label"])
        ranked = sorted(((len(v), k) for k, v in votes.items() if k not in ("unclear",)), reverse=True)
        if not ranked:
            recommended = ""
        elif len(ranked) > 1 and ranked[0][0] == ranked[1][0]:
            recommended = "mixed"
        else:
            recommended = ranked[0][1]
        label = {**{k: f"{k}안 ({v})" for k, v in options.items()}, "mixed": "두 안 병행", "": "판단 보류"}
        common = [f"{len(answers)}개 답 모두 시험 전 짧은 복습이 필요하다는 데에는 같음"] if answers else []
        diffs = [f"{label.get(k, k)}: {', '.join(v)}" for k, v in votes.items() if k != "unclear"]
        if "unclear" in votes:
            diffs.append(f"입장 불분명: {', '.join(votes['unclear'])}")
        return {
            "method": self.name,
            "conclusion": f"{label.get(recommended, recommended)} 쪽이 많음" if recommended else "답이 갈리지 않을 만큼 모이지 않음",
            "common": common,
            "differences": diffs,
            "recommendation": (f"{label.get(recommended, recommended)}" + (f" — {context}" if context else ""))
            if recommended else "선생님 판단 필요",
            "evidence": [f"{a['label']} ({a['seconds']}초): {_short(a['text'])}" for a in answers],
            "stances": stances,
            "recommended": recommended,
        }


SYNTH_PROMPT = """여러 AI 비서가 같은 질문에 답했습니다. 학원 강사가 바로 결정할 수 있게 종합의견을 써 주세요.
질문: {question}
선택지: {options}
선생님·학생 맥락(개인정보 없음): {context}
비서별 답 (도착 순):
{answers}

JSON 하나만 출력하세요. 키:
"conclusion": 한두 문장 결론,
"common": 공통점 목록,
"differences": 차이점 목록 (어느 비서가 어떤 입장인지 이름을 붙여),
"recommendation": 맥락을 반영한 추천 한두 문장,
"evidence": 근거 목록 ("<비서 이름>: <그 비서가 한 말 요약>"),
"stances": {{"<비서 id>": "<선택지 키 또는 mixed 또는 빈 문자열>"}},
"recommended": 선택지 키 또는 "mixed"."""


def _first_json(text: str) -> dict[str, Any] | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


class ModelSynthesizer:
    name = "model"

    def __init__(self, model: Any) -> None:
        self.model = model
        self.name = f"model:{getattr(model, 'model', '?')}"

    def synthesize(self, question, options, answers, context=""):
        from langchain_core.messages import HumanMessage

        from ..trace import message_text

        listing = "\n".join(f"- [{a['id']}] {a['label']} ({a['seconds']}초): {a['text']}" for a in answers) or "(답 없음)"
        prompt = SYNTH_PROMPT.format(question=question, options=json.dumps(options, ensure_ascii=False),
                                     context=context or "-", answers=listing)
        raw = message_text(self.model.invoke([HumanMessage(prompt)]).content)
        data = _first_json(raw)
        if data is None:  # keep the model's text rather than inventing a structure
            fallback = RuleSynthesizer().synthesize(question, options, answers, context)
            return {**fallback, "method": self.name + " (JSON 아님: 규칙 보조)", "conclusion": _short(raw, 300)}
        out = {k: data.get(k, [] if k in ("common", "differences", "evidence") else "") for k in SECTIONS}
        stances = data.get("stances") if isinstance(data.get("stances"), dict) else {}
        out["stances"] = {a["id"]: str(stances.get(a["id"], stance_of(a["text"], options))) for a in answers}
        rec = str(data.get("recommended", ""))
        out["recommended"] = rec if rec in options or rec == "mixed" else ""
        out["method"] = self.name
        return out
