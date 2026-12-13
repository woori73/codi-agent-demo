#!/usr/bin/env bash
# Records the 6 demo cases.
#   Real model + device (submission logs):  scripts/record_runs.sh
#   Keyless trial (scripted fake model):    FAKE=1 scripts/record_runs.sh
# Extra args are passed to every run, e.g. --allow-real-device.
# Output: runs/ (real) or runs/examples_fake/ (FAKE=1). Override with RUNS_DIR=...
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

run() { "$PY" -m codi_demo run ${MODE[@]+"${MODE[@]}"} --runs-dir "$RUNS_DIR" "$@" ${EXTRA[@]+"${EXTRA[@]}"}; }
EXTRA=("$@")

echo "== 1/6 approve: 2026-12-15 (test-prep lesson missed)"
run --date 2026-12-15 --case 1_approve_testprep --auto-approve
echo "== 2/6 approve: 2026-12-16 (one needed, one already made up)"
run --date 2026-12-16 --case 2_approve_mixed --auto-approve
echo "== 3/6 approve: 2026-12-18 (one needed, one free-study hour)"
run --date 2026-12-18 --case 3_approve_mixed --auto-approve
echo "== 4/6 reject: 2026-12-17"
run --date 2026-12-17 --case 4_reject --auto-reject "학부모와 통화해서 가능한 시간을 먼저 확인한 뒤 일정 확정"
echo "== 5/6 no make-up needed: 2026-12-19"
run --date 2026-12-19 --case 5_no_makeup_needed --auto-approve
echo "== 6/6 screen-read retry: 2026-12-18 (first read injected empty)"
run --date 2026-12-18 --case 6_screen_read_retry --auto-approve --inject-empty-first-read

echo "done: logs in $RUNS_DIR"
