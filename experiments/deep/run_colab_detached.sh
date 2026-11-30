#!/usr/bin/env bash
# Run the harness on a Colab GPU as a detached process and poll it.
# Long streaming `colab exec` calls can lose their connection; here the job is
# started with nohup on the VM, and short exec calls report progress and copy
# the CSV and log back after every poll. The VM is stopped only after the job
# ends; if this script is interrupted, re-run it with SESSION=<name> RESUME=1.
#
# Single session (default):
#   COLAB_AUTH=adc DEEP_ARGS="--dataset cifar10 --real-twins --seeds 0 1 2" \
#       bash experiments/deep/run_colab_detached.sh
#
# One session per seed, run one after another (SEEDS unset = single session):
#   COLAB_AUTH=adc SEEDS="0 1 2" DEEP_ARGS="--dataset cifar10 --real-twins" \
#       bash experiments/deep/run_colab_detached.sh
#   Each seed gets its own session (<SESSION>-s<seed>), CSV, log and reveal file
#   (deep_<dataset>_s<seed>.csv etc.). Its --seeds list in DEEP_ARGS is replaced
#   by the single seed. If a session disappears (exec reports 'not found' three
#   times in a row), the note is written to that seed's log and the next seed starts.
set -uo pipefail
colab() { command colab ${COLAB_AUTH:+--auth "$COLAB_AUTH"} "$@"; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="${SESSION:-deep-unlearn-$(date -u +%Y%m%d-%H%M%S)}"
DEEP_ARGS="${DEEP_ARGS:---dataset cifar10 --real-twins --seeds 0 1 2}"
OUT_DIR="${OUT_DIR:-$PWD/results}"
POLL="${POLL:-300}"
SEEDS="${SEEDS:-}"
DATASET=cifar10; prev=""
for tok in $DEEP_ARGS; do [ "$prev" = "--dataset" ] && DATASET="$tok"; prev="$tok"; done
mkdir -p "$OUT_DIR"

# DEEP_ARGS without any --seeds list (the list is replaced per seed).
base_args() {
  local out="" skip=0 tok
  for tok in $DEEP_ARGS; do
    if [ "$tok" = "--seeds" ]; then skip=1; continue; fi
    if [ "$skip" = 1 ] && [[ "$tok" != --* ]]; then continue; fi
    skip=0; out="$out $tok"
  done
  printf '%s' "${out# }"
}

# run_session SESSION SEED   (SEED empty = single session with DEEP_ARGS as given)
# Returns 0 when the job finished and its outputs were copied, 1 on setup failure,
# 2 when the session disappeared.
run_session() {
  local S="$1" seed="$2" tag="" args csv_r log_r rev_r csv_l log_l rev_l STATUS out rc nf=0
  if [ -n "$seed" ]; then
    tag="_s$seed"
    args="$(base_args) --seeds $seed"
  else
    args="$DEEP_ARGS"
  fi
  csv_r="/content/deep_${DATASET}${tag}.csv"; log_r="/content/run_${DATASET}${tag}.log"
  rev_r="/content/deep_${DATASET}${tag}_reveal.json"
  csv_l="$OUT_DIR/deep_${DATASET}${tag}.csv"; log_l="$OUT_DIR/run_${DATASET}${tag}.log"
  rev_l="$OUT_DIR/deep_${DATASET}${tag}_reveal.json"
  args="$args --out $csv_r"
  echo "session: $S${seed:+ (seed $seed)}"

  if [ -z "${RESUME:-}" ]; then
    setup_fail() { [ -n "$seed" ] && colab stop -s "$S" >/dev/null 2>&1; return 1; }
    colab new --gpu T4 -s "$S" || setup_fail || return 1
    colab upload -s "$S" "$HERE/fl_unlearn_torch.py" /content/fl_unlearn_torch.py || setup_fail || return 1
    colab upload -s "$S" "$HERE/colab_entry.py" /content/colab_entry.py || setup_fail || return 1
    START="$(mktemp)"
    cat > "$START" <<PY
import subprocess, os
env = dict(os.environ, DEEP_ARGS="$args", PYTHONUNBUFFERED="1")
p = subprocess.Popen("nohup python /content/colab_entry.py > $log_r 2>&1; echo EXIT=\$? >> $log_r",
                     shell=True, cwd="/content", env=env, start_new_session=True)
print("started", p.pid)
PY
    colab exec -s "$S" --timeout 120 -f "$START" || { rm -f "$START"; setup_fail; return 1; }
    rm -f "$START"
  fi

  STATUS="$(mktemp)"
  cat > "$STATUS" <<PY
import re
t = open("$log_r", errors="replace").read().replace("\r", "\n")
lines = [l for l in t.splitlines() if l.strip() and "B/s]" not in l and "it/s]" not in l]
print("\n".join(lines[-6:]))
PY
  while true; do
    sleep "$POLL"
    out="$(timeout 240 colab exec -s "$S" --timeout 120 -f "$STATUS" 2>&1)"; rc=$?
    if [ "$rc" -ne 0 ]; then
      if printf '%s' "$out" | grep -qi "not found"; then nf=$((nf + 1)); else nf=0; fi
      if [ "$nf" -ge 3 ]; then
        echo "$(date -u +%H:%M:%S) session $S not found 3 times in a row; abandoning ${seed:+seed $seed}; no further downloads" | tee -a "$log_l"
        rm -f "$STATUS"
        return 2
      fi
      echo "poll failed (will retry)"; continue
    fi
    nf=0
    echo "---- $(date -u +%H:%M:%S) ${seed:+seed $seed}"; echo "$out" | cut -c1-200
    timeout 300 colab download -s "$S" "$csv_r" "$csv_l" >/dev/null 2>&1 || true
    timeout 300 colab download -s "$S" "$log_r" "$log_l" >/dev/null 2>&1 || true
    if echo "$out" | grep -q "^EXIT="; then break; fi
  done
  colab download -s "$S" "$csv_r" "$csv_l" >/dev/null 2>&1 || true
  colab download -s "$S" "$log_r" "$log_l" >/dev/null 2>&1 || true
  colab download -s "$S" "$rev_r" "$rev_l" >/dev/null 2>&1 || true
  rm -f "$STATUS"
  colab stop -s "$S" >/dev/null 2>&1 || true
  return 0
}

if [ -z "$SEEDS" ]; then
  run_session "$SESSION" "" || exit 1
  echo "done; outputs in $OUT_DIR"
else
  summary=""
  for s in $SEEDS; do
    rc=0; run_session "${SESSION}-s$s" "$s" || rc=$?
    case "$rc" in
      0) summary="$summary seed $s: done;" ;;
      2) summary="$summary seed $s: session lost;" ;;
      *) summary="$summary seed $s: setup failed;" ;;
    esac
    echo "seed $s finished with status $rc"
  done
  echo "summary:${summary}"
  echo "done; outputs in $OUT_DIR"
fi
