# 코디 — LangChain판

> **코디 — LangChain판**은 실제 제품 「코디」(학원 원장을 위한 개인 AI 비서실장 앱)의 핵심을 LangChain **deepagents** 로 작게 다시 만든 판입니다.
> 코디의 핵심 그대로 **이벤트를 감지하고 → 판단하고 → 승인을 먼저 받고 → 실행**하며, **여러 AI 비서에게 물어 종합**하고,
> **휴대폰 비서 앱 다루는 법을 빨리 익히고**, **모든 단계를 LangSmith에 기록**합니다.
> **실제 실행**은 Claude 모델 + 실제 휴대폰(adb) + LangSmith(키가 있을 때)이고, **가짜 실행**(`--fake-model --fake-phone`)은
> 스크립트 가짜 모델(LLM 아님)·스크립트 답·가상 휴대폰·**가상 시간**입니다 — 화면과 문서에 「가짜 실행 · 가상 시간」이 찍힙니다.
> 영상용 라이브 패널: `watch ... --panel` → `out/<케이스>/panel.html` 을 브라우저로 열면 1초마다 갱신됩니다 (서버·인터넷 불필요).

<p align="center"><img src="assets/codi_logo.png" alt="코디" width="96"></p>

## 개요 — 학원 강사의 학습 코치 에이전트 (LangChain Deep Agents)

> 한국어 설명이 먼저, [English](#english) 가 뒤에 있습니다.
> 모든 학생·학부모·학교·전화번호는 **가상 데이터**입니다 (학생A… / 010-0000-000X / 가상 학교).

## 1. 사용자와 문제

| | |
|---|---|
| 사용자 | 학원 강사 (가상) — 담당 학생 학생A~학생E |
| 목표 | 학교 시험 전에 학생마다 약한 개념을 바로잡는다 |
| 선호 (`data/profile.json`) | 학생별 설명 방식 순서(그림/예시/단계별), 복습 문제 최대 10개, 일요일 수업 없음, 학부모 연락은 반복될 때만 |
| 문제 | 채점지가 쌓여도 "누가 어떤 개념을 또 틀렸는지, 전에 어떤 방식으로 설명했는지"를 매번 손으로 맞춰 봐야 하고, 같은 설명을 반복하다 시험이 온다 |

**시키지 않아도** 이벤트(채점지 도착·채점 정정·시험 날짜 변경·21시 점검)를 보고 할 일을 알아채고,
할 일이 있으면 **바로 쓸 수 있는 복습 계획 + 워크시트 초안**을 만들고 휴대폰 캘린더에 복습 시간을 **승인 후** 넣습니다.
**개입할 이유가 없으면 아무것도 하지 않습니다** (중복 채점지, 이미 해결된 개념의 단순 실수, 보류된 제안의 재제안 등).

## 2. 입력 이벤트와 판단

입력은 이벤트 리플레이(`data/events/*.jsonl`)입니다. 한 줄이 이벤트 하나입니다.

| 이벤트 | 예 | 에이전트가 판단할 것 |
|---|---|---|
| `graded_sheet_arrived` | `{"type":"graded_sheet_arrived","at":"2026-12-14T17:00","file":"data/sheets/A_…json"}` | 새 정보인가(내용 해시로 중복 확인)? 오답이 한 번의 실수인가 개념 빈틈인가? 복습했던 개념을 또 틀렸으면 **설명 방법을 바꾼다**(써 본 방식·결과·학생 선호 근거). 시험이 가까운 순서 |
| `regrade_corrected` | 7번이 채점 오류였음 | 그 문항이 제안의 유일한 근거면 **제안 철회**, 캘린더에 이미 넣었으면 **삭제 제안**(승인) |
| `exam_date_changed` | 영어 12/28 → 12/18 | 잡아 둔 복습이 시험 뒤가 되면 **새 시간 제안 + 옛 일정 삭제 제안**(승인), 영향 없으면 조용히 |
| `scheduled_check` | 21:00 | 보류된 제안은 새 정보 없이 **다시 제안하지 않음**. 할 일 없으면 기록만 |

판단 기준은 시스템 프롬프트에 **목표로** 적혀 있고(if 규칙표가 아님), 실제 실행은 Claude 가 근거(채점지·학습 기록·이전 상태·캘린더)를 읽고 정합니다.

### 결과물 (바로 쓸 수 있는 것)

`out/<케이스>/NN_<학생>_plan.md` — 대상/목표, 시험 D-day, 제안 시간, 개념별 판단(오답 유형·반복 여부),
**고른 설명 방식과 바꾼 이유**, 워크시트(설명 + 문제 + 정답), 근거(채점지 문항 번호 + 학습 기록 줄).
철회 시 `NN_<학생>_withdrawal.md`. 예시: [`runs/examples_fake/out/2_method_change/01_학생B_plan.md`](runs/examples_fake/out/2_method_change/01_학생B_plan.md)

외부 효과가 있는 작업은 휴대폰의 **데모 캘린더에 복습 시간 추가 / 삭제**, **학부모 문자 작성 화면 열기(보내지 않음)** 뿐이며 모두 **사람 승인 후**에만 실행됩니다.

## 3. 구조

```mermaid
flowchart LR
    E[(events/*.jsonl<br/>리플레이)] --> R[replay<br/>이벤트마다 새 스레드]
    P[(profile.json)] --> R
    R --> A[Deep Agent<br/>create_deep_agent · Claude]
    A -->|계획| TD[write_todos]
    A -->|워크시트 초안| W[[하위 에이전트<br/>worksheet-writer]]
    W --> PB[get_problem_bank]
    A -->|읽기| T1[read_graded_sheet<br/>get_learning_history<br/>get_previous_state<br/>read_calendar<br/>read_phone_screen]
    A -->|로컬 결과| T2[write_review_plan → out/<br/>record_decision → state]
    A -->|휴대폰 쓰기 요청| H{{interrupt_on<br/>사람 승인}}
    H -->|승인| T3[add_calendar_event<br/>remove_calendar_event<br/>prepare_message 보내기 직전 정지]
    H -->|거절 + 보류 사유| S[(state/*.json<br/>보류 기록)]
    T3 --> D[PhoneDriver<br/>Fake · ADB]
    A --> L[(runs/*.json<br/>+ LangSmith 선택)]
```

| 파일 | 역할 |
|---|---|
| `src/codi_demo/agent.py` | `create_deep_agent(model, tools, system_prompt, middleware=[TodoListMiddleware, Trace], subagents=[worksheet-writer], interrupt_on, checkpointer)`, 승인 루프, 이벤트 리플레이 |
| `src/codi_demo/tools.py` | 읽기 5 + 로컬 결과 2 + 승인 필요 휴대폰 쓰기 3 (+ 하위 에이전트용 `get_problem_bank`). **보내기 도구 없음** |
| `src/codi_demo/state.py` | 상태 저장소: 처리한 채점지 해시, 제안(진행/예정/보류/철회), 넣은 캘린더 일정, 정정·시험 변경 |
| `src/codi_demo/data.py` | 가상 데이터 읽기 (`data/`) |
| `src/codi_demo/phone/` | `PhoneDriver`, 보내기 버튼 차단, 가짜/ADB 백엔드 |
| `src/codi_demo/redact.py` | 화면 읽기 가림 |
| `src/codi_demo/trace.py` | 실행 로그 JSON (이벤트별로 입력·근거·도구 호출·승인·결과 묶음) |
| `src/codi_demo/fake_model.py` | 키 없이 체험용 **스크립트 가짜 모델 (LLM 아님)** |
| `src/codi_demo/assistants/` | 여러 AI 비서에게 묻기: 설정(+로컬 덮어쓰기), Claude API·휴대폰 앱·가짜 백엔드, 도착 순서 패널, 종합의견, 빨리 익히기 기억 |

## 4. Deep Agents 가 수행하는 단계

1. **읽기로 확인**: `get_previous_state`(이미 한 일·보류·처리한 채점지 해시) → `read_graded_sheet` → `get_learning_history` → `read_calendar`.
2. **판단**: 새 정보인지, 실수인지 개념 빈틈인지, 반복이면 어떤 설명 방식으로 바꿀지, 시험까지 며칠인지. 개입하지 않으면 `record_decision(no_action)` 만 남기고 끝.
3. **계획**: deepagents/langchain 내장 플래너 `write_todos` 로 할 일 목록을 남김 (로그의 `plan` 이벤트).
4. **위임**: 하위 에이전트 `worksheet-writer` 에게 `task` 로 JSON brief(개념·방식·바꾼 이유·문제 수 상한·근거)를 넘겨 워크시트 초안만 받음. 판단은 메인 에이전트가 함 (로그의 `subagent` 이벤트).
5. **결과물**: `write_review_plan` 으로 계획 문서 저장, `record_decision(propose)` 로 제안 등록.
6. **승인 후 실행**: `add_calendar_event` / `remove_calendar_event` / `prepare_message` 는 `interrupt_on` 으로 멈춰 사람에게 묻고, 승인 시 실행 → `read_phone_screen` 으로 확인(비면 최대 3번 재시도). 거절하면 보류 사유를 상태에 저장해 다음 점검에서 재제안하지 않음.
7. **보고**: 개입 여부와 이유, 한 일, 보류한 일과 사유, 문서 경로.

## 5. 해커톤 요건 대응표

| 요건 | 구현 |
|---|---|
| 사용자: 대상·목표·선호 1개 이상 | `data/profile.json` (`user.target/goal`, `preferences.*`) — 이벤트마다 프롬프트에 그대로 들어감 |
| 입력 = 이벤트 | `python -m codi_demo watch --events data/events/<시나리오>.jsonl` (로컬 이벤트 리플레이: 파일 도착·정정·일정 변경·정해진 시각) |
| Deep Agents 핵심 작업 + 이전 상태 확인 읽기 도구 | `deepagents.create_deep_agent` (설치된 v0.7.49 소스를 읽고 실제 API 사용). 읽기 도구 `get_previous_state`, `read_graded_sheet`, `get_learning_history`, `read_calendar`, `read_phone_screen` |
| 계획 (planning) | `TodoListMiddleware` 의 `write_todos` (이 deepagents 버전은 기본 스택에 넣지 않아 `middleware=` 로 명시 추가). 로그의 `plan` 이벤트 |
| 하위 에이전트 | `subagents=[{"name": "worksheet-writer", "description", "system_prompt", "tools": [get_problem_bank]}]` — 휴대폰 도구 없음, 초안만 |
| 바로 쓸 수 있는 결과 1개 | `out/…_plan.md` 복습 계획 + 워크시트 (설명 방식 변경 이유·근거 포함) |
| 통제: 개입 이유 없으면 아무것도 안 함 | 중복(3), 해결된 개념의 실수(8), 21시 점검(1·5) → `outcome: silent` |
| 외부 효과는 승인 후 | `interrupt_on` 3개 도구 + `InMemorySaver` 체크포인터. 거절 → 보류 사유 기록, 재제안 안 함 |
| 추적 | `runs/<시각>_<케이스>.json`: 이벤트별 입력, 읽은 근거, 모든 도구 호출·인자·결과, 계획·하위 에이전트, 승인 결정·사유, 최종 행동 또는 보류 사유. LangSmith 선택 (실행 이름 `codi-demo:<케이스>:<이벤트>`) |
| 모델 | `ChatAnthropic` (`ANTHROPIC_API_KEY`), 기본 `claude-sonnet-5-5` (`--model`/`CODI_MODEL`). 프롬프트 캐싱은 deepagents 가 넣는 `AnthropicPromptCachingMiddleware` 가 자동 적용 |
| 개인화 | 같은 이벤트 + `data/profile_alt.json` (케이스 6) → 설명 방식(예시→그림), 요일(토→월), 문제 수(6→5), 학부모 연락(안 함→작성 화면 준비)이 바뀜 |

## 기존 자산과 새로 구현한 범위

- **기존 자산**: 운영 중인 서비스의 코드·데이터는 **하나도 쓰지 않았습니다**. 오픈소스 `deepagents`·LangChain·LangGraph, Android `adb`·`uiautomator`, 휴대폰의 기본 캘린더/메시지 앱만 사용합니다.
- **새로 구현**: 이 저장소의 데모 코드 전부 — 이벤트 리플레이, 상태 저장소, 도구 12+1개, 승인 루프, 여러 AI 비서 패널·빨리 익히기 기억, 실행 로그, 화면 가림, 가짜/ADB 휴대폰 드라이버, 스크립트 가짜 모델, 가상 데이터, 테스트.

## 케이스 (녹화 스크립트 `scripts/record_runs.sh`)

| # | 케이스 | 이벤트 | 기대 행동 |
|---|---|---|---|
| 1 | 정상 | 학생A 채점지 → 21시 점검 | 새 개념 빈틈(관계대명사 what) → 계획 + 토요일 복습 승인·추가, 현재완료 표기 실수는 메모만, 21시엔 조용 |
| 2 | 같은 개념 반복 | 학생B 채점지 | '예시'로 복습했던 기울기를 또 틀림 → **'그림'으로 방법 변경**, 반복이라 학부모 문자 작성 화면 준비(보내지 않음) |
| 3 | 중복 | 같은 채점지 2번 | 두 번째는 **침묵**, 로그에 「새 정보 없음」 |
| 4 | 정정 | 학생C 채점지 → 7번 채점 오류 정정 | 제안 **철회** + 철회 메모 + 캘린더 일정 **삭제(승인)** |
| 5 | 거절 | 학생D 채점지(거절) → 21시 점검 | 보류 사유 기록, 21시에 **재제안 안 함** |
| 6 | 선호 변경 | 1과 같은 이벤트 + `profile_alt.json` | 다른 설명 방식·요일·문제 수·학부모 연락 |
| 7 | 시험 날짜 변경 | 학생A 채점지 → 영어 시험 12/18로 앞당김 | 복습이 시험 뒤가 됨 → 새 시간(12/15) 추가 + 옛 일정 삭제, 둘 다 승인 |
| 8 | 해결된 개념 | 학생E 채점지(해결된 개념의 계산 실수뿐) → 21시 | **둘 다 침묵** |
| 9 | 화면 읽기 재시도 | 1과 같음, 첫 화면 읽기를 비움 | 다시 읽고 계속 (로그에 `fault_injection`) |
| 10 | 여러 AI 비서에게 묻기 (1회차) | `9_ask_assistants.jsonl` (`ask_opinions`) | 승인 카드 → 도착 순서·초 → 종합의견 → 선생님 결정. 앱 다루는 법을 화면에서 찾아 기억 |
| 11 | 같은 질문 (2회차) | 같음, 같은 기억 파일 | 익힌 방법으로 바로 보냄 → `howto_timing.md` 에 1회차 vs 2회차 |

영상 흐름 제안: 사용자·문제(이 표 1) → 케이스 1 정상 실행 → 케이스 3(중복)·4(정정)·5(거절) 중 하나 → 결과 문서와 로그.

## 5-1. 여러 AI 비서에게 묻고 종합하기 (`ask_assistants`)

선생님이 「학생B 기울기 복습, A안 vs B안?」처럼 물으면(이벤트 `ask_opinions`) 코디가 학습 기록·선호로 맥락을 붙여
**여러 AI 비서**(Claude API + 휴대폰의 비서 앱들)에게 같은 질문을 보내고, **도착한 순서대로 걸린 초와 함께** 보여 준 뒤
**종합의견**(결론→공통→차이→추천→근거, 누가 무슨 말을 했는지 표시)을 내고, **결정은 선생님이** 합니다.

- **승인 먼저**: `ask_assistants` 는 `interrupt_on` 으로 멈춥니다. 카드에 **나갈 문장 그대로**(학생 이름은 「이 학생」, 번호 가림)와 받는 비서가 나오고, 승인 전에는 아무것도 보내지 않습니다. 거절하면 아무 곳에도 보내지 않습니다.
- **AI에게만**: 설정에 있는 AI 앱 패키지에만 보내며, 메신저·문자 앱 패키지는 설정 단계에서 거부합니다. 사람에게는 보내지 않습니다.
- **시간 표시**: 답이 올 때마다 `1. ChatGPT 앱 — 35초` + 짧은 답, 기다리는 비서는 한 줄. 60초에 상태 한 줄, 3분이면 그만 기다리고 받은 답으로 종합합니다. 결과: `out/<케이스>/assistants.md`, `assistants.json`.
- **결정**: `decide_opinion` (승인 카드에서 `y`=추천안, `A`/`B`/`mixed`=직접 선택, `n`=모두 거절) → `record_decision(adopt|decline)`. 비서별 통계(걸린 초, 답했는지, 채택/부분/미채택, 분류)가 상태에 저장되고 `get_previous_state` 로 다음 판단에 쓰입니다.
- **빨리 익히기**: 휴대폰 앱마다 입력칸·보내기 버튼·답 위치·통하는 실행 방법(공유 텍스트 / 실행 후 입력)을 처음에 `uiautomator` 화면에서 찾아 `state/howto_memory.json` (기기+앱별, git 제외, 시리얼은 해시로만)에 저장합니다. 다음부터는 찾기 없이 바로 실행하고, 기억한 위치가 안 맞으면 한 번만 다시 찾아 고칩니다. 실행마다 걸린 시간을 남겨 `out/<케이스>/howto_timing.md` 와 LangSmith 메타데이터(`codi_dispatch`, `codi_howto_timing`)에 1회차 vs 이후를 보여 줍니다. 앱별 코드는 없습니다 — 설정에 넣은 어떤 앱이든 같은 방법으로 익힙니다.

```bash
# 가짜 실행 (키·폰 없이, 가상 시간): 두 번 돌려 빨라지는 것 확인
python -m codi_demo watch --events data/events/9_ask_assistants.jsonl --fake-model --fake-phone --case ask1 --reset-howto
python -m codi_demo watch --events data/events/9_ask_assistants.jsonl --fake-model --fake-phone --case ask2
# 실제 실행 (Claude 키 + 폰, 승인 카드에서 y):
python -m codi_demo watch --events data/events/9_ask_assistants.jsonl --allow-real-device
# 영상용 라이브 패널 (out/<케이스>/panel.html 을 브라우저로 열어 두기, 승인은 콘솔에서)
python -m codi_demo watch --events data/events/9_ask_assistants.jsonl --allow-real-device --panel
```

**라이브 패널 (`--panel`)**: 실행이 `out/<케이스>/panel.html`(+ `panel.json`)을 바뀔 때마다 통째로 다시 씁니다. 페이지는 1초마다 스스로 새로 고치므로
**파일을 브라우저로 열기만 하면** 됩니다(file:// 에서 막히는 fetch 를 쓰지 않음, 외부 리소스 없음, 실행이 끝나면 새로 고침 멈춤).
보이는 것: 코디 로고 + 「코디 · LangChain판」, 감지→판단→승인→실행 단계, 지금 이벤트, 할 일(write_todos), 승인 카드(승인은 콘솔에서),
도착 순서대로의 비서 답과 초, 60초 상태, 종합의견, 선생님 결정, 빨리 익히기 시간표, 「모든 단계는 LangSmith에 기록됩니다」.
모든 글자는 HTML 이스케이프하고, 전화번호 모양 숫자는 가리며, API 키·기기 시리얼 같은 비밀 환경변수 값은 패널에 쓰기 전에 지웁니다.
Windows: `start out\9_ask_assistants\panel.html` · Mac: `open out/9_ask_assistants/panel.html`.

**노트북에서만 쓸 비서 앱 추가** (공개 전 앱 이름이 저장소에 들어가지 않게): `data/assistants.local.example.json` 을
`data/assistants.local.json` 으로 복사해 `id`, `label`(표시 이름), `backend: "phone_app"`, `package`, `launch.method`, `category` 를 적습니다.
이 파일은 git 에서 제외되며 `data/assistants.json` 위에 덮어씌워집니다(같은 id 는 덮어쓰기, 새 id 는 추가, `"enabled": false` 로 끄기).
패키지 이름 찾기: Windows `adb shell pm list packages | findstr <단어>`, Mac `adb shell pm list packages | grep <단어>`.

**한계**: 각 앱이 공유(SEND) 텍스트를 입력칸에 채우는지는 실제 폰에서 확인하지 못했습니다(`verified: false`). 텍스트를 받지 않는 앱은
adb 가 한글을 입력하지 못해 「보내지 못함」으로 표시되고 나머지 비서는 계속 진행합니다. 답은 화면 글자를 두 번 연속 같게 읽으면 끝난 것으로 봅니다.
가짜 실행의 답·시간·빨라진 배수는 시뮬레이션입니다(화면과 문서에 「가상 시간」 표시). 영상 대본: [`docs/VIDEO_SCENES.md`](docs/VIDEO_SCENES.md).

## 6. 설치 — Windows 노트북 (Android Studio 없이)

대상 예: Windows 11, 8GB RAM, 디스크 여유 24GB. **Android Studio 는 설치하지 않습니다.**

### 6-1. 공통: Python

1. Python 3.11 이상 설치 (설치 화면에서 *Add python.exe to PATH* 체크).
2. PowerShell 에서:
   ```powershell
   cd codi-agent-demo
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -e ".[dev]"      # 정확한 버전 고정은 requirements.txt
   copy .env.example .env       # 메모장으로 열어 값 채우기
   python -m pytest -q          # 모두 통과해야 함
   ```
3. 키 없이 바로 체험: `python -m codi_demo watch --events data/events/1_normal.jsonl --fake-model --fake-phone`

### 6-2. 기본 경로: 본인 안드로이드 폰 + Platform-Tools(adb)만

1. **adb 설치**: 안드로이드 개발자 사이트의 *SDK Platform-Tools for Windows* zip 을 받아 `C:\Android\platform-tools` 에 풉니다 (약 15MB).
2. **PATH 추가** (PowerShell, 사용자 범위):
   ```powershell
   [Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path","User") + ";C:\Android\platform-tools", "User")
   ```
   새 PowerShell 창을 열고 `adb version` 확인.
3. **폰 개발자 옵션**: 설정 → 휴대전화 정보 → 소프트웨어 정보 → 「빌드번호」 7번 탭 → 설정 → 개발자 옵션 → **USB 디버깅 켜기**.
   (일부 제조사 폰은 Windows 용 제조사 USB 드라이버가 필요할 수 있습니다.)
4. USB 연결 → 폰의 「USB 디버깅 허용」 팝업에서 허용 → `adb devices` 에 `<시리얼>  device` 가 보이면 성공.
5. `.env` 에 넣기:
   ```
   ANTHROPIC_API_KEY=...                 # 실제 모델 실행 시
   CODI_DEMO_DEVICE_SERIAL=<adb devices 의 시리얼>
   CODI_DEMO_CALENDAR_ACCOUNT=<데모용 구글 계정 이메일>
   ```
6. 폰에서 **Google 캘린더**를 기본 캘린더 앱으로, **Google 메시지**(또는 기본 문자 앱)를 준비합니다.
   데모 구글 계정을 폰에 추가하고 캘린더 동기화를 켭니다.
7. 실행 (첫 동작 전에 폰 모델명을 보여 주고 y/N 확인을 받습니다):
   ```powershell
   python -m codi_demo watch --events data/events/1_normal.jsonl --allow-real-device
   ```

#### 본인 폰 사용 체크리스트

- [ ] 녹화 동안 **방해 금지 모드** 켜기 (알림·개인 메시지가 화면/로그에 나오지 않게).
- [ ] **데모 전용 Google 계정**을 폰에 추가하고 `CODI_DEMO_CALENDAR_ACCOUNT` 에 그 이메일 입력.
      캘린더 작성 화면에서 데모 계정을 확인하지 못하면 에이전트는 **저장하지 않고 멈춥니다**.
- [ ] `CODI_DEMO_DEVICE_SERIAL` 을 내 폰 시리얼로 설정 (다른 기기에는 동작하지 않음).
- [ ] **USB 디버깅은 데모하는 동안만 켜고, 끝나면 끄기** (개발자 옵션 → USB 디버깅 끄기, 「USB 디버깅 권한 승인 취소」도 누르기).
- [ ] 끝난 뒤 **데모 일정 삭제, 준비만 된 문자 초안 삭제, 데모 계정 제거**.
- [ ] 문자는 가짜 번호(010-0000-000X)로만 준비되며 코드가 다른 번호를 거부합니다. 그래도 보내기는 절대 누르지 마세요.

### 6-2-1. USB 선이 없을 때: Wi-Fi 무선 디버깅 (안드로이드 11 이상)

블루투스로는 adb를 쓸 수 없습니다. 대신 노트북과 폰이 **같은 Wi-Fi**에 있으면 선 없이 연결할 수 있습니다.

1. 폰: 설정 → 개발자 옵션 → **무선 디버깅** 켜기 → **페어링 코드로 기기 페어링** → 화면에 나온 `IP:포트`와 6자리 코드를 봅니다.
2. 노트북: `adb pair <IP:포트>` → 6자리 코드를 입력합니다(처음 한 번).
3. 폰의 무선 디버깅 첫 화면에 나온 **IP 주소 및 포트**(페어링용과 다름)로 `adb connect <IP:포트>` → `adb devices`에 보이면 연결 완료.
4. 무선 연결은 일련번호가 `IP:포트`로 보이고 연결할 때마다 바뀝니다. `.env`의 `CODI_DEMO_DEVICE_SERIAL`에는 바뀌지 않는 폰 고유 번호를 넣습니다: `adb shell getprop ro.serialno`로 확인.
5. 데모가 끝나면 무선 디버깅을 끕니다. 공공 Wi-Fi에서는 쓰지 않습니다.

### 6-3. 대안 경로: 가벼운 에뮬레이터 (명령줄 도구만, IDE 없이)

폰을 쓸 수 없을 때만. 대략적인 디스크 사용량 (환경마다 다름):

| 항목 | 크기(대략) |
|---|---|
| JDK 17 (sdkmanager 실행용) | 0.3 GB |
| cmdline-tools + platform-tools | 0.2 GB |
| emulator 패키지 | 0.4 GB |
| 시스템 이미지 1개 (API 34, x86_64) | 압축 해제 후 약 4~6 GB |
| AVD 1개 (데이터 2GB 로 제한) | 2~4 GB |
| **합계** | **약 7~11 GB** |

1. Windows 기능 켜기 → **Windows 하이퍼바이저 플랫폼** 체크 후 재부팅 (BIOS 가상화 VT-x 켜짐 필요).
2. JDK 17 설치. *Command line tools only* zip 을 받아 `C:\Android\cmdline-tools\latest\` 에 풉니다
   (그 안에 `bin\sdkmanager.bat` 이 있어야 함). PATH 에 `C:\Android\cmdline-tools\latest\bin`, `C:\Android\emulator` 추가.
3. 설치 (캘린더·메시지 앱을 받기 위해 Play 스토어 포함 이미지 권장):
   ```powershell
   sdkmanager --sdk_root=C:\Android "platform-tools" "emulator" "system-images;android-34;google_apis_playstore;x86_64"
   avdmanager create avd -n codi_demo -k "system-images;android-34;google_apis_playstore;x86_64" -d pixel_5
   ```
4. `%USERPROFILE%\.android\avd\codi_demo.avd\config.ini` 에서 `hw.ramSize=2048`, `disk.dataPartition.size=2G` 로 수정.
5. 실행: `emulator -avd codi_demo -memory 2048 -no-boot-anim -no-snapshot`
6. 에뮬레이터에서 데모 구글 계정 로그인 → Google 캘린더 설치·첫 실행 마무리 → `adb devices` 에 `emulator-5554` 확인.
7. `python -m codi_demo watch --events data/events/1_normal.jsonl` (에뮬레이터는 `--allow-real-device` 불필요).

8GB RAM 에서는 에뮬레이터 실행 중 다른 프로그램을 닫으세요.

### 6-4. Mac

`brew install --cask android-platform-tools` 로 adb 설치 후 6-2 와 같습니다. 에뮬레이터는 Apple Silicon 이면
`arm64-v8a` 이미지를 쓰세요. 녹화 스크립트는 macOS 기본 bash 로 동작합니다.


## 7. 실행

### 심사위원 재현 경로 (키 1개, 휴대폰 없이 — 실제 Claude + 가상 휴대폰)

새 폴더에 소스 ZIP을 풀고 시작합니다. 노트북 전용 비서 목록 `data/assistants.local.json`은 들어 있지 않아야 합니다(ZIP에는 없음). Windows는 긴 경로 오류를 피하려고 짧은 경로(예: `C:\codi`)에 푸세요.

**Windows (PowerShell)**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m pytest -q                      # 모두 통과
copy .env.example .env                   # .env 에 ANTHROPIC_API_KEY 만 채움
python -m codi_demo watch --events data/events/4_regrade_withdraw.jsonl --fake-phone --auto-approve
```

**macOS · Linux (bash)**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m pytest -q                      # 모두 통과
cp .env.example .env                     # .env 에 ANTHROPIC_API_KEY 만 채움
python -m codi_demo watch --events data/events/4_regrade_withdraw.jsonl --fake-phone --auto-approve
```

**개인화 확인** — 같은 이벤트 파일을 기본 설정과 바꾼 설정으로 한 번씩 돌립니다(두 OS 같은 명령).

```bash
python -m codi_demo watch --events data/events/1_normal.jsonl --fake-phone --auto-approve                                   # 기본 profile.json
python -m codi_demo watch --events data/events/1_normal.jsonl --fake-phone --auto-approve --profile data/profile_alt.json    # 바꾼 설정
```

| 케이스 | 명령에 붙일 것 | 기대 결과 (제출 기록 `runs/examples_real/`) |
|---|---|---|
| 4 채점 정정 → 철회 | `--auto-approve` | 1회차 제안·일정 추가 → 정정 후 `withdraw` + 일정 삭제 승인 (`*_regrade4.json`) |
| 1 기본 | `--auto-approve` | 개념 오해 2건 → 복습 제안·일정(예시 방식, 6문제), 21시 점검은 침묵 |
| 6 선호 변경 (`6_preference_change.jsonl`은 `1_normal.jsonl`과 같은 내용) | `--auto-approve --profile data/profile_alt.json` | 같은 채점지인데 그림 방식·5문제 + 학부모 문자 준비(보내지 않음) |
| 3 중복 | `--auto-approve` | 같은 채점지 재업로드 → `no_action` (중복 개입 없음) |
| 8 이미 해결 | `--auto-approve` | 해결된 개념의 계산 실수 → 침묵(메모만 남김, `light_note`) |
| 5 거절 → 보류 | `--auto-reject "다음 주 수업에서 직접 다룸"` | 일정 추가 거절 → 보류 기록, 21시 점검에서 다시 제안하지 않음 |

실제 모델이라 문구·시간 선택은 실행마다 조금 다를 수 있지만, 위 행동(개입/침묵/철회/보류)은 같아야 합니다.


```bash
python -m codi_demo watch --events data/events/1_normal.jsonl              # 대화형 승인 (도구 이름·인자 표시, y/n + 보류 사유)
python -m codi_demo watch --events data/events/1_normal.jsonl --auto-approve
python -m codi_demo watch --events data/events/5_reject_hold.jsonl --auto-reject "다음 주 수업에서 직접"
python -m codi_demo watch --events data/events/6_preference_change.jsonl --profile data/profile_alt.json
python -m codi_demo watch --events data/events/1_normal.jsonl --fake-model --fake-phone   # 키·폰 없이
```

옵션: `--case 이름`, `--profile 파일`, `--state 파일`(기본 `state/<케이스>.json`, 실행마다 새로 시작), `--keep-state`(이전 상태 이어서 —
같은 채점지를 다시 넣으면 침묵), `--out-dir`(기본 `out/<케이스>`), `--model`, `--runs-dir`, `--allow-real-device`, `--inject-empty-first-read`.

**녹화** (11개 케이스):
```bash
scripts/record_runs.sh                       # 실제 모델 + 폰/에뮬레이터 → runs/, 문서는 runs/out/
scripts/record_runs.sh --allow-real-device   # 본인 폰
FAKE=1 scripts/record_runs.sh                # 가짜 모드 → runs/examples_fake/
```
Windows 는 Git Bash 에서 실행하세요. 실제 로그는 내용을 확인한 뒤 `runs/examples_real/` 로 옮겨 커밋합니다 (`runs/*.json` 은 git 제외).

> `runs/examples_fake/` 는 **스크립트 가짜 모델(LLM 아님)** 의 결과입니다. 제출용 로그는 실제 Claude 모델로 만듭니다.

### LangSmith (선택)

`.env` 에 `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=...`, `LANGSMITH_PROJECT=codi-demo` 를 넣으면 LangChain 이 자동으로 추적을 보냅니다.
이벤트마다 실행 이름 `codi-demo:<케이스>:<이벤트 유형>`, 태그 `codi-demo`·케이스·이벤트 유형, 메타데이터에 이벤트 원문이 붙고,
하위 에이전트 실행도 같은 추적 아래에 들어갑니다. 로그의 `meta.langsmith_tracing / langsmith_project` 로 켜졌는지 확인할 수 있습니다.
화면 읽기 결과는 모델에 넘기기 전에 가려지므로 LangSmith 에도 가린 값만 갑니다.

## 8. 전·후 측정 방법

같은 이벤트(예: 채점지 3장 + 정정 1건)를 두고 **손으로 할 때**와 **에이전트로 할 때**를 각각 잽니다.

1. 휴대폰 스톱워치를 켜고 「채점지를 연 순간」부터 「캘린더에 복습 시간을 넣고 문서를 저장한 순간」까지 잽니다.
2. 같은 구간에서 **화면 탭 수**를 셉니다 (다른 사람이 옆에서 바를 그어 세면 정확합니다). 에이전트 쪽은 승인 y/n 입력과 휴대폰에서 직접 누른 것만 셉니다.
3. 결과의 질도 적습니다: 반복 개념을 놓쳤는지, 설명 방식을 바꿨는지, 중복·정정에 잘못 반응했는지.

| 이벤트 | 방식 | 걸린 시간 (분:초) | 탭/입력 수 | 놓친 것·잘못 반응한 것 | 메모 |
|---|---|---|---|---|---|
| 채점지 도착 (새 빈틈) | 손 | | | | |
| 채점지 도착 (새 빈틈) | 에이전트 | | | | |
| 같은 개념 반복 | 손 | | | | |
| 같은 개념 반복 | 에이전트 | | | | |
| 중복 채점지 | 손 | | | | |
| 중복 채점지 | 에이전트 | | | | |
| 채점 정정 | 손 | | | | |
| 채점 정정 | 에이전트 | | | | |

에이전트 실행 시간은 로그의 `started_at`/`finished_at` 과 이벤트별 `trigger`→`trigger_result` 시각으로도 확인할 수 있습니다.

## 9. 안전 설계

| 장치 | 위치 | 테스트 |
|---|---|---|
| 휴대폰 쓰기 전 사람 승인 (추가·삭제·문자) | `agent.py` `interrupt_on` | `test_agent_flow.py` |
| 거절 = 보류 사유 저장, 재제안 안 함 | `agent._on_reject`, `state.hold` | `test_rejection_records_hold_reason_and_is_not_reproposed` |
| **보내기 도구 없음** | `tools.py` | `test_tool_set_has_no_send_tool` |
| 보내기 버튼(보내기/전송/Send/send id) 탭 거부 | `PhoneDriver.tap` | `test_tap_refuses_send_element…`, `test_adb_tap_refuses_send_button` |
| 실기기 삭제는 자동화하지 않음 (선생님이 캘린더 앱에서 직접) | `PhoneDriver.remove_calendar_event` 기본값 | `test_remove_calendar_event_left_to_teacher…` |
| 에뮬레이터만 기본 허용 | `AdbPhoneDriver.ensure_safe_device` | `test_real_device_refused_by_default` |
| 실기기: `--allow-real-device` + `CODI_DEMO_DEVICE_SERIAL` 일치 + 모델명 보여 주고 y 확인 | 같은 곳 | `test_real_device_*` |
| 문자 수신자는 010-0000-XXXX 가짜 번호만 | `require_fake_number` | `test_require_fake_number_*`, `test_prepare_message_refuses_…` |
| 캘린더는 데모 계정만, 확인 못 하면 저장 안 함 | `select_calendar_account` | `test_add_calendar_event_stops_without_save…` |
| 화면 읽기 가림 | `redact.py` | `test_redactor_*`, `test_read_phone_screen_tool_redacts…` |
| 모델에 학부모 번호를 주지 않음 (라벨만) | `data.py` | `test_learning_history_has_labels_but_no_phone_numbers` |
| 채점지는 `data/` 안의 파일만 읽음 | `Workspace.resolve` | `test_sheet_outside_data_dir_is_refused` |
| 가짜 데이터만 | `data/` | `test_sample_data_contains_only_fake_numbers` |
| 비서 질문은 승인 후에만, 거절 시 아무것도 안 보냄 | `interrupt_on` `ask_assistants` | `test_question_needs_approval_before_any_dispatch`, `test_rejected_question_sends_nothing` |
| 비서 질문은 AI 앱에만 (메신저 패키지 거부), 학생 이름·번호 가림 | `assistants/base.py`, `phone_app.AdbAssistantPhone`, `tools.prepare_question` | `test_config_refuses_messaging_app`, `test_adb_assistant_phone_only_targets_configured_ai_apps`, `test_prepare_question_masks_student_labels_and_numbers` |

## 10. 테스트

```bash
python -m pytest -q
```
given/when/then 구조. 가짜 모델 + 가짜 폰으로 실제 Deep Agent 그래프(승인 인터럽트, write_todos, 하위 에이전트 포함)를 이벤트 리플레이로 끝까지 돌립니다.

## 11. 알려진 한계

- **판단은 실제 모델에 달려 있습니다.** `--fake-model` 은 데모 데이터에 맞춘 고정 규칙이라 판단 능력을 보여 주지 않습니다. 실제 Claude 실행 결과는 실행마다 문구·시간 선택이 조금씩 다를 수 있습니다.
- `read_calendar` 는 **데이터 파일**(`data/calendar.json`)의 바쁜 시간을 읽습니다. ADB 백엔드에서도 휴대폰의 실제 캘린더를 긁어 오지 않습니다 (개인 일정 보호). 휴대폰에는 쓰기(데모 계정)만 합니다.
- ADB 백엔드는 캘린더 일정 **삭제를 자동화하지 않습니다**. 승인 후에도 "선생님이 캘린더 앱에서 직접 삭제"로 기록하고 멈춥니다 (가짜 폰에서는 실제로 삭제).
- 채점지는 가상 JSON 입니다. 사진 채점지 인식은 범위 밖입니다.
- 상태 저장소는 로컬 JSON 하나이며 동시 실행을 고려하지 않습니다.
- 실제 휴대폰은 갤럭시 폴드 한 대에서 AI 앱 질문 보내기(`ask_assistants`)만 검증했습니다(`*_real2.json`). 캘린더 추가·삭제는 가상 휴대폰으로 시연합니다. 앱 화면 구조는 제조사·버전마다 달라, 휴대폰 앱 답은 화면에 보이는 부분만 읽히거나 시간 초과가 날 수 있습니다.
- LangSmith 추적은 제출 기록 실행에서 확인했습니다(프로젝트 `codi-demo`). 공개 링크는 제공하지 않으며, 키를 넣고 실행하면 같은 단계가 기록됩니다.

---

<a id="english"></a>
# English

**Codi — LangChain edition**: a small version of the owner's real product *Codi* (a personal AI chief-of-staff app
for an academy owner) rebuilt with LangChain **deepagents**: detect an event → judge → approval first → act; ask several
AI assistants and synthesize; learn how to drive phone apps quickly; trace everything (LangSmith). Real mode = Claude +
real phone (adb); fake mode (`--fake-model --fake-phone`) = scripted fake model (not an LLM), scripted answers, simulated
phone and virtual time. `watch ... --panel` writes a live, self-refreshing `out/<case>/panel.html` for the video.

**Codi demo** is a learning-coach agent for an academy teacher, built on **LangChain Deep Agents**.
All students, parents, schools and numbers are **fictional** (학생A… / 010-0000-000X).

## User and problem
User: an academy teacher. Goal: fix each student's weak concepts before the school exam. Preferences
(`data/profile.json`): explanation style order per student (picture / example / step-by-step), at most 10 review
problems, no sessions on Sunday, contact parents only for repeated issues.

## What it does
Input is an **event replay** (`data/events/*.jsonl`): `graded_sheet_arrived`, `regrade_corrected`,
`exam_date_changed`, `scheduled_check` (21:00). For each event the agent decides, without being asked, whether
anything needs doing. If so it writes a ready-to-use **review plan + worksheet draft** (`out/<case>/*.md`: chosen
explanation method and *why it changed*, evidence = sheet item numbers + history lines) and, **after human approval**,
adds a review session to the phone's demo calendar (or removes one, or opens a prefilled parent SMS without sending).
If there is no reason to intervene — duplicate sheet, careless slip on an already-resolved concept, a held proposal
without new information — it **does nothing** and only logs why.

## Deep Agents steps
1. Read: `get_previous_state` → `read_graded_sheet` → `get_learning_history` → `read_calendar`.
2. Judge: new info? slip or concept gap? reviewed concept wrong again → change the *method* (styles tried, results,
   preference)? exam proximity? Otherwise `record_decision(no_action)` and stop.
3. Plan with the built-in `write_todos` (`TodoListMiddleware`, added explicitly via `middleware=` because this
   deepagents version does not include it by default).
4. Delegate the worksheet draft to the `worksheet-writer` subagent (`subagents=[...]`, only tool: `get_problem_bank`).
   The main agent stays the decider.
5. Save the plan (`write_review_plan`), register the proposal (`record_decision(propose)`).
6. Phone writes (`add_calendar_event`, `remove_calendar_event`, `prepare_message`) pause via `interrupt_on`; on
   approval they run and are verified with `read_phone_screen`; a rejection is stored as a hold reason and not
   re-proposed without new information.
7. Report.

## Requirements mapping
| Rule | Implementation |
|---|---|
| User: target, goal, preference | `data/profile.json`, injected into every event prompt |
| Input = events | `python -m codi_demo watch --events data/events/<scenario>.jsonl` |
| Deep Agents + read tool for previous state | `create_deep_agent` (v0.7.49 source read); `get_previous_state` + 4 more read tools |
| Planning / subagent | `write_todos` / `worksheet-writer` |
| Usable result | `out/…_plan.md` |
| Control | silent on duplicate / resolved / held; every external effect behind `interrupt_on` approval |
| Trace | `runs/<ts>_<case>.json` grouped per input event: inputs, evidence, every tool call, plan, subagent, approvals + reasons, final action or hold reason; optional LangSmith |
| Personalization | case 6: same events + `profile_alt.json` → different style, weekday, problem count, parent contact |

## Existing assets vs. newly built
No code or data from any production service is used. Open-source `deepagents`/LangChain/LangGraph, Android `adb`
and the phone's stock Calendar/Messages apps are used as-is. Everything in this repository (event replay, state store,
tools, approval loop, trace, redaction, phone drivers, scripted fake model, fake data, tests) is new.

## Cases
1 normal · 2 same concept wrong again → method changed · 3 duplicate → silent · 4 regrade → withdraw + remove ·
5 rejection → hold reason, not re-proposed · 6 preference change → different behaviour · 7 exam moved earlier →
re-slot · 8 slip on resolved concept → silent · 9 screen-read retry · 10/11 ask several AI assistants (1st run learns
how to drive each app, 2nd run is faster). `FAKE=1 scripts/record_runs.sh` writes
`runs/examples_fake/` (scripted fake model, **not an LLM**); `scripts/record_runs.sh` uses Claude.

## Asking several AI assistants
Event `ask_opinions` (`data/events/9_ask_assistants.jsonl`): the approval-gated tool `ask_assistants` sends one
(masked) question to Claude via the API and to assistant apps on the phone (SEND intent / deep link / launch-and-type,
configured in `data/assistants.json`, plus an optional git-ignored `data/assistants.local.json` overlay for apps that
must not appear in the repo). Answers are printed in arrival order with seconds; a status line at 60 s; a 3-minute
cap; then a synthesis (conclusion → common → differences → recommendation → evidence). The teacher decides via the
approval-gated `decide_opinion` (approve / pick another option / reject); per-assistant stats are saved. Locators for
each app are discovered from `uiautomator dump` once and kept in `state/howto_memory.json`; later runs skip discovery
(timings in `out/<case>/howto_timing.md` and LangSmith metadata). Whether each app accepts shared text was not verified
on a real phone; adb cannot type Korean. Video shot list: `docs/VIDEO_SCENES.md`.

## Setup (Windows, no Android Studio)
1. Python 3.11+, `python -m venv .venv`, `.venv\Scripts\Activate.ps1`, `pip install -e ".[dev]"`, `copy .env.example .env`.
2. **Primary: your own Android phone over USB.** Download *SDK Platform-Tools for Windows*, unzip to
   `C:\Android\platform-tools`, add it to the user PATH, enable Developer options → USB debugging, accept the RSA
   prompt, check `adb devices`. Set `CODI_DEMO_DEVICE_SERIAL` (must equal the serial) and
   `CODI_DEMO_CALENDAR_ACCOUNT` (dedicated demo Google account). Run with `--allow-real-device`; the model name is
   shown and a y/N confirmation is required before the first action.
3. **Fallback: command-line emulator** (no IDE): enable *Windows Hypervisor Platform*, install JDK 17 and
   cmdline-tools, `sdkmanager "platform-tools" "emulator" "system-images;android-34;google_apis_playstore;x86_64"`,
   `avdmanager create avd -n codi_demo ...`, set `hw.ramSize=2048` and `disk.dataPartition.size=2G`. Roughly 7–11 GB disk.
4. Mac: `brew install --cask android-platform-tools`, then the same steps.

**Using your own phone:** turn on Do Not Disturb while recording; add a demo Google account and set
`CODI_DEMO_CALENDAR_ACCOUNT` (if the editor cannot be confirmed on that account, nothing is saved); keep USB debugging
on only during the demo and turn it off (and revoke authorizations) afterwards; delete demo events, drafts and the demo
account afterwards.

## Run
```bash
python -m codi_demo watch --events data/events/1_normal.jsonl [--fake-model] [--fake-phone] \
    [--auto-approve | --auto-reject "reason"] [--profile data/profile_alt.json] [--keep-state]
scripts/record_runs.sh            # 9 cases with Claude
FAKE=1 scripts/record_runs.sh     # keyless, writes runs/examples_fake/
```
LangSmith: set `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT=codi-demo`; each event becomes a
run named `codi-demo:<case>:<event type>`.

## Before/after measurement
Time the manual process and the agent run on the same events with a stopwatch (from opening the sheet to the session
being on the calendar and the plan saved), count taps/inputs, and note missed repeats or wrong reactions to duplicates
and corrections. Use the table in section 8.

## Safety design
No send tool; `PhoneDriver.tap` refuses send-like elements; deletion on a real phone is left to the teacher;
emulator-only by default; a real device needs `--allow-real-device` + matching `CODI_DEMO_DEVICE_SERIAL` + a human
confirmation; SMS recipients must match `010-0000-XXXX`; calendar writes only to the demo account; screen reads are
redacted before they reach the model, the log or LangSmith; the model never sees parent numbers; sheets are read only
from `data/`. All data is fake.

## Known limits
Judgment quality depends on the real model (the fake model is fixed rules); `read_calendar` reads the data file, not
the phone's real calendar; the ADB backend does not automate deletion; sheets are JSON, not photos; the state store is
a single local JSON file; real-device behaviour and LangSmith delivery were not verified in the build environment.

## License
MIT
