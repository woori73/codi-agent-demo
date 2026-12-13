# Codi demo — 학원 원장의 개인 에이전트 (LangChain Deep Agents)

> 한국어 설명이 먼저, [English](#english) 가 뒤에 있습니다.
> 모든 학생·학부모·전화번호는 **가상 데이터**입니다 (학생A, 학생B… / 010-0000-000X).

## 1. 무엇을 하나

원장이 날짜 하나를 말하면 에이전트가:

1. (가상) 출결부를 읽어 결석생을 찾고,
2. **Deep Agents** 가 학생마다 보강이 필요한지 판단하고 이유를 남깁니다
   (시험 대비 수업을 놓침 → 필요 / 이미 보충함·진도 없는 시간 → 불필요),
3. 휴대폰 작업 **직전마다 원장에게 승인**을 받습니다 (거절하면 「보류 사유」 기록),
4. 승인되면 안드로이드 폰의 **캘린더에 보강 일정을 저장**하고, 학부모 **안내 문자를 작성 화면까지만** 준비한 뒤
   **보내기 직전에 멈춥니다**. 그리고 화면을 읽어 결과를 확인합니다,
5. 한 일 / 보류한 일과 사유 / 보강 불필요 판단을 보고합니다.

모든 실행은 `runs/<시각>_<케이스>.json` 에 입력·판단·도구 호출·승인 결정·최종 결과가 남습니다.

> **제출용 실행 로그는 실제 Claude 모델로 만든 것입니다.** `--fake-model` 은 키 없이 체험·테스트하기 위한
> **스크립트 가짜 모델(LLM 아님)** 이며, `runs/examples_fake/` 의 로그는 이 가짜 모드 결과입니다.
> 실제 모델 로그는 `runs/examples_real/` 에 따로 추가합니다.

## 2. 구조

```mermaid
flowchart LR
    U[원장 CLI] -->|날짜| A[Deep Agent<br/>create_deep_agent<br/>Claude]
    A -->|읽기| T1[check_absences<br/>data/sample_attendance.json]
    A -->|판단 기록| T5[record_decision]
    A -->|쓰기 요청| H{{interrupt_on<br/>사람 승인}}
    H -->|승인| T3[add_calendar_event]
    H -->|승인| T4[prepare_message<br/>보내기 직전 정지]
    H -->|거절 + 보류 사유| A
    A -->|읽기| T2[read_phone_screen<br/>가림 처리]
    T2 & T3 & T4 --> D[PhoneDriver]
    D --> F[FakePhoneDriver<br/>메모리]
    D --> B[AdbPhoneDriver<br/>adb · uiautomator]
    A --> L[(runs/*.json<br/>+ LangSmith 선택)]
```

| 파일 | 역할 |
|---|---|
| `src/codi_demo/agent.py` | `create_deep_agent(model, tools, system_prompt, interrupt_on, checkpointer)` 조립과 승인 루프 (`Command(resume=...)`) |
| `src/codi_demo/tools.py` | 도구 5개 (읽기 2, 승인 필요 쓰기 2, 판단 기록 1). **보내기 도구 없음** |
| `src/codi_demo/phone/` | `PhoneDriver` 인터페이스, 보내기 버튼 차단, 가짜/ADB 백엔드 |
| `src/codi_demo/redact.py` | 화면 읽기 결과 가림 (우리 작업 문구·UI 라벨만 남기고 숫자 가림) |
| `src/codi_demo/trace.py` | 실행 로그 JSON |
| `src/codi_demo/fake_model.py` | 키 없이 체험용 스크립트 가짜 모델 |

## 3. 해커톤 요건 대응표

| 요건 | 구현 |
|---|---|
| 핵심 판단은 Deep Agents | `deepagents.create_deep_agent` (v0.7.49 소스를 읽고 실제 API 사용). 보강 필요 판단·일정 선택·문구 작성·재시도·보고를 에이전트가 함 |
| 읽기 도구 1개 이상 | `check_absences(date)`, `read_phone_screen()` |
| 사람 승인 (HITL) | `interrupt_on={"add_calendar_event": …, "prepare_message": …}` + `InMemorySaver` 체크포인터. 승인/거절(보류 사유) |
| 추적 가능성 | 실행마다 `runs/<timestamp>_<case>.json`: 입력, 판단(record_decision + 모델 발화), 모든 도구 호출·인자·결과, 승인 결정·사유, 최종 보고. LangSmith 선택 |
| 모델 | `langchain-anthropic` `ChatAnthropic`, `ANTHROPIC_API_KEY` 환경변수. 기본 `claude-sonnet-5-5` (`--model`/`CODI_MODEL` 로 변경). 프롬프트 캐싱은 deepagents 가 넣는 `AnthropicPromptCachingMiddleware` 가 자동 적용 |
| 키 없이 실행 | `--fake-model` (스크립트 가짜 모델), `--fake-phone` |
| 안전 | 보내기 도구 없음, 보내기 버튼 탭 거부, 에뮬레이터 기본, 실기기는 시리얼 표식+확인, 가짜 번호만 허용, 캘린더는 데모 계정만, 화면 로그 가림 |

## 4. 설치 — Windows 노트북 (Android Studio 없이)

대상 예: Windows 11, 8GB RAM, 디스크 여유 24GB. **Android Studio 는 설치하지 않습니다.**

### 4-1. 공통: Python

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
3. 키 없이 바로 체험: `python -m codi_demo run --date 2026-12-18 --fake-model --fake-phone`

### 4-2. 기본 경로: 원장 본인 안드로이드 폰 + Platform-Tools(adb)만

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
   python -m codi_demo run --date 2026-12-18 --allow-real-device
   ```

#### 본인 폰 사용 체크리스트

- [ ] 녹화 동안 **방해 금지 모드** 켜기 (알림·개인 메시지가 화면/로그에 나오지 않게).
- [ ] **데모 전용 Google 계정**을 폰에 추가하고 `CODI_DEMO_CALENDAR_ACCOUNT` 에 그 이메일 입력.
      캘린더 작성 화면에서 데모 계정을 확인하지 못하면 에이전트는 **저장하지 않고 멈춥니다**.
- [ ] `CODI_DEMO_DEVICE_SERIAL` 을 내 폰 시리얼로 설정 (다른 기기에는 동작하지 않음).
- [ ] **USB 디버깅은 데모하는 동안만 켜고, 끝나면 끄기** (개발자 옵션 → USB 디버깅 끄기, 「USB 디버깅 권한 승인 취소」도 누르기).
- [ ] 끝난 뒤 **데모 일정 삭제, 준비만 된 문자 초안 삭제, 데모 계정 제거**.
- [ ] 문자는 가짜 번호(010-0000-000X)로만 준비되며 코드가 다른 번호를 거부합니다. 그래도 보내기는 절대 누르지 마세요.

### 4-2-1. USB 선이 없을 때: Wi-Fi 무선 디버깅 (안드로이드 11 이상)

블루투스로는 adb를 쓸 수 없습니다. 대신 노트북과 폰이 **같은 Wi-Fi**에 있으면 선 없이 연결할 수 있습니다.

1. 폰: 설정 → 개발자 옵션 → **무선 디버깅** 켜기 → **페어링 코드로 기기 페어링** → 화면에 나온 `IP:포트`와 6자리 코드를 봅니다.
2. 노트북: `adb pair <IP:포트>` → 6자리 코드를 입력합니다(처음 한 번).
3. 폰의 무선 디버깅 첫 화면에 나온 **IP 주소 및 포트**(페어링용과 다름)로 `adb connect <IP:포트>` → `adb devices`에 보이면 연결 완료.
4. 무선 연결은 일련번호가 `IP:포트`로 보이고 연결할 때마다 바뀝니다. `.env`의 `CODI_DEMO_DEVICE_SERIAL`에는 바뀌지 않는 폰 고유 번호를 넣습니다: `adb shell getprop ro.serialno`로 확인.
5. 데모가 끝나면 무선 디버깅을 끕니다. 공공 Wi-Fi에서는 쓰지 않습니다.

### 4-3. 대안 경로: 가벼운 에뮬레이터 (명령줄 도구만, IDE 없이)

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
7. `python -m codi_demo run --date 2026-12-18` (에뮬레이터는 `--allow-real-device` 불필요).

8GB RAM 에서는 에뮬레이터 실행 중 다른 프로그램을 닫으세요.

### 4-4. Mac

`brew install --cask android-platform-tools` 로 adb 설치 후 4-2 와 같습니다. 에뮬레이터는 Apple Silicon 이면
`arm64-v8a` 이미지를 쓰세요. 녹화 스크립트는 macOS 기본 bash 로 동작합니다.

## 5. 실행

```bash
python -m codi_demo run --date 2026-12-18                 # 대화형 승인 (도구 이름·인자 표시, y/n + 보류 사유)
python -m codi_demo run --date 2026-12-18 --auto-approve
python -m codi_demo run --date 2026-12-17 --auto-reject "학부모 통화 후 결정"
python -m codi_demo run --date 2026-12-18 --fake-model --fake-phone   # 키·폰 없이
```

옵션: `--case 이름`, `--model 모델ID`, `--runs-dir 폴더`, `--allow-real-device`, `--inject-empty-first-read`(첫 화면 읽기를 비워 재시도 시연, 로그에 `fault_injection` 으로 표시).

**6개 케이스 녹화** (승인 3, 거절 1, 보강 불필요 1, 화면 읽기 재시도 1):

```bash
scripts/record_runs.sh                       # 실제 모델 + 폰/에뮬레이터 → runs/
scripts/record_runs.sh --allow-real-device   # 본인 폰
FAKE=1 scripts/record_runs.sh                # 가짜 모드 → runs/examples_fake/
```
Windows 는 Git Bash 에서 실행하거나 위 `python -m codi_demo run …` 6줄을 그대로 실행하세요.
실제 로그는 내용을 확인한 뒤 `runs/examples_real/` 로 옮겨 커밋합니다 (`runs/*.json` 은 git 에서 제외).

### LangSmith (선택)

`.env` 에 `LANGSMITH_TRACING=true`, `LANGSMITH_API_KEY=...`, (선택) `LANGSMITH_PROJECT=codi-demo` 를 넣으면
LangChain 이 자동으로 추적을 보냅니다. 실행 이름은 `codi-demo:<케이스>`, 태그 `codi-demo`.
화면 읽기 결과는 모델에 넘기기 전에 가려지므로 LangSmith 에도 가린 값만 갑니다.

## 6. 안전 설계

| 장치 | 위치 | 테스트 |
|---|---|---|
| 휴대폰 쓰기 전 사람 승인 | `agent.py` `interrupt_on` | `test_agent_flow.py` |
| **보내기 도구 없음** | `tools.py` | `test_tool_set_has_no_send_tool` |
| 보내기 버튼(보내기/전송/Send/send id) 탭 거부 | `PhoneDriver.tap` | `test_tap_refuses_send_element…`, `test_adb_tap_refuses_send_button` |
| 에뮬레이터만 기본 허용 | `AdbPhoneDriver.ensure_safe_device` | `test_real_device_refused_by_default` |
| 실기기: `--allow-real-device` + `CODI_DEMO_DEVICE_SERIAL` 일치 + 모델명 보여 주고 y 확인 | 같은 곳 | `test_real_device_*` |
| 문자 수신자는 010-0000-XXXX 가짜 번호만 | `require_fake_number` | `test_require_fake_number_*`, `test_prepare_sms_refuses_*` |
| 캘린더는 데모 계정만, 확인 못 하면 저장 안 함 | `select_calendar_account` | `test_add_calendar_event_stops_without_save…` |
| 화면 읽기 가림 (우리 문구·UI 라벨만, 전화번호·긴 숫자 가림) | `redact.py` | `test_redactor_*`, `test_read_phone_screen_tool_redacts…` |
| 모델에 학부모 번호를 주지 않음 (라벨만) | `data.py` | `test_absences_lists_only_absent…` |
| 가짜 데이터만 | `data/` | `test_sample_data_contains_only_fake_numbers` |

## 7. 테스트

```bash
python -m pytest -q
```
given/when/then 구조. 가짜 모델 + 가짜 폰으로 실제 Deep Agent 그래프(승인 인터럽트 포함)를 끝까지 돌립니다.

## 8. 한계

- 실제 기기·에뮬레이터 동작은 이 저장소를 만든 환경에서 검증하지 못했습니다 (adb 경로는 가짜 adb 로 단위 테스트).
  캘린더/메시지 앱 화면 구조는 제조사·버전마다 달라, 계정 선택 화면을 못 찾으면 저장하지 않고 멈추도록 했습니다.
- `-t vnd.android.cursor.item/event` INSERT 인텐트를 받는 캘린더 앱이 여러 개면 앱 선택 창이 뜹니다. 기본 앱을 정해 두세요.

---

<a id="english"></a>
# English

**Codi demo** is a personal agent for an academy owner, built on **LangChain Deep Agents**.
All students, parents and numbers are **fictional** (학생A… / 010-0000-000X).

## Overview
Given a date, the agent (1) reads fake attendance and finds absent students, (2) decides per student whether a
make-up class is needed and records why, (3) **asks the human before every phone write** (approve, or reject with a
reason recorded as 「보류 사유」), (4) on approval adds the class to the Android **Calendar** and opens the parent
**SMS composer prefilled, stopping right before Send**, then reads the screen to verify, and (5) reports what was
done, what was held and why. Every run writes `runs/<timestamp>_<case>.json`.

> **Submitted run logs come from the real Claude model.** `--fake-model` is a scripted stand-in (not an LLM) so you
> can try the demo and run tests without a key; `runs/examples_fake/` contains fake-mode logs only.

## Architecture
See the mermaid diagram above. `agent.py` builds the agent with
`create_deep_agent(model, tools, system_prompt, interrupt_on, checkpointer)` and drives the approval loop with
`Command(resume={"decisions": [...]})`. Phone access goes through the `PhoneDriver` interface
(`FakePhoneDriver` in memory, `AdbPhoneDriver` via `adb` + `uiautomator dump`).

## Hackathon requirements mapping
| Rule | Implementation |
|---|---|
| Core judgment by Deep Agents | `deepagents.create_deep_agent` (API taken from the installed v0.7.49 source) |
| ≥1 read tool | `check_absences`, `read_phone_screen` |
| Human-in-the-loop | `interrupt_on` for `add_calendar_event`, `prepare_message`; `InMemorySaver` checkpointer |
| Traceability | per-run JSON (input, decisions, every tool call/args/result, approvals + reasons, final report); optional LangSmith |
| Model | `ChatAnthropic` reading `ANTHROPIC_API_KEY`; default `claude-sonnet-5-5`, configurable; prompt caching via deepagents' automatic `AnthropicPromptCachingMiddleware` |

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
python -m codi_demo run --date 2026-12-18 [--fake-model] [--fake-phone] [--auto-approve | --auto-reject "reason"]
scripts/record_runs.sh            # 6 cases: 3 approvals, 1 rejection, 1 no make-up, 1 screen-read retry
FAKE=1 scripts/record_runs.sh     # keyless, writes runs/examples_fake/
```
LangSmith: set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` (optional `LANGSMITH_PROJECT`).

## Safety design
No send tool; `PhoneDriver.tap` refuses any element whose text/description/id matches 보내기/전송/Send/send;
emulator-only by default; a real device needs `--allow-real-device` + matching `CODI_DEMO_DEVICE_SERIAL` + a human
confirmation; SMS recipients must match `010-0000-XXXX`; calendar writes only to the demo account; screen reads are
redacted (only our own text and whitelisted UI labels survive, phone-like and long digit strings are masked) before
they reach the model, the run log or LangSmith; the model never sees parent numbers, only labels. All data is fake.

## License
MIT
