#!/usr/bin/env bash
# Replays the demo scenarios (data/events/*.jsonl) and writes one run log per scenario.
#   Real model + device (submission logs):  scripts/record_runs.sh
#   Keyless trial (scripted fake model):    FAKE=1 scripts/record_runs.sh
# Extra args are passed to every run, e.g. --allow-real-device.
# Cases 10/11 ask several AI assistants (real run: Claude API + assistant apps on the phone; the
# question goes only to AI apps). They share state/howto_record.json so 11 shows the speedup.
# Output: runs/ (real) or runs/examples_fake/ (FAKE=1), plans in <runs dir>/out/<case>/.
set -euo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
if [[ "${FAKE:-0}" == "1" ]]; then
  MODE=(--fake-model --fake-phone)
  RUNS_DIR="${RUNS_DIR:-runs/examples_fake}"
else
  MODE=()
  RUNS_DIR="${RUNS_DIR:-runs}"
fi
EXTRA=("$@")

run() {
  local case="$1"; shift
  "$PY" -m codi_demo watch ${MODE[@]+"${MODE[@]}"} --case "$case" --runs-dir "$RUNS_DIR" \
    --out-dir "$RUNS_DIR/out/$case" --state "state/$case.json" "$@" ${EXTRA[@]+"${EXTRA[@]}"}
}
E=data/events

echo "== 1/11 normal: concept gap -> plan + review session (approved)"
run 1_normal --events $E/1_normal.jsonl --auto-approve
echo "== 2/11 same concept wrong again after review -> explanation method changed + parent draft"
run 2_method_change --events $E/2_method_change.jsonl --auto-approve
echo "== 3/11 duplicate sheet -> silent"
run 3_duplicate --events $E/3_duplicate.jsonl --auto-approve
echo "== 4/11 regrade correction -> withdraw + remove calendar event (approved)"
run 4_regrade_withdraw --events $E/4_regrade_withdraw.jsonl --auto-approve
echo "== 5/11 human rejection -> hold reason, not re-proposed at 21:00"
run 5_reject_hold --events $E/5_reject_hold.jsonl --auto-reject "시험 전 주말 일정이 이미 꽉 참. 다음 주 수업 시간에 직접 다룰 예정"
echo "== 6/11 preference change (profile_alt) -> different style/day/contact"
run 6_preference_change --events $E/6_preference_change.jsonl --profile data/profile_alt.json --auto-approve
echo "== 7/11 exam moved earlier -> re-slot"
run 7_exam_date_changed --events $E/7_exam_date_changed.jsonl --auto-approve
echo "== 8/11 slip on a resolved concept -> silent"
run 8_resolved_silent --events $E/8_resolved_silent.jsonl --auto-approve
echo "== 9/11 screen-read retry (first read injected empty)"
run 9_screen_read_retry --events $E/1_normal.jsonl --auto-approve --inject-empty-first-read

echo "== 10/11 ask several AI assistants (1st run: learns how to drive each app; approval card first)"
run 10_ask_assistants_first --events $E/9_ask_assistants.jsonl --auto-approve \
  --howto-memory "state/howto_record.json" --reset-howto
echo "== 11/11 same question again (2nd run: uses the learned how-to, faster) -> out/.../howto_timing.md"
run 11_ask_assistants_second --events $E/9_ask_assistants.jsonl --auto-approve \
  --howto-memory "state/howto_record.json"

echo "done: logs in $RUNS_DIR"
