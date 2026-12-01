#!/usr/bin/env bash
# Run the harness on a Colab GPU as a detached process and poll it.
# Long streaming `colab exec` calls can lose their connection; here the job is
# started with nohup on the VM, and short exec calls report progress and copy
# the outputs back after every poll. The VM is stopped only after the job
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
#
# Staged sessions (STAGE_PLAN set, SEEDS required): each seed runs every stage
# spec in order, one new session per (seed, spec). Specs are separated by '|':
#   COLAB_AUTH=adc SEEDS="0 1 2" STAGE_PLAN="targets|shadows:0 1|shadows:2 3" \
#       DEEP_ARGS="--dataset cifar10 --real-twins --cnn large --local-epochs 5 --p 0.5 --rounds 100" \
#       bash experiments/deep/run_colab_detached.sh
#   targets         original model, operators, targets phi file
#   shadows:<ids>   shadow ids, space separated, trained in one session
#   Outputs per seed (prefix = deep_<dataset>, the names fl_unlearn_torch.py writes):
#     deep_<dataset>_s<seed>_targets.csv, _targets_phi.npz, _targets_reveal.json
#     deep_<dataset>_s<seed>_shadows_<ids>.csv, .npz, _reveal.json
#   When every session is done, combine them locally (needs numpy and torch):
#     python experiments/deep/combine_ulira.py --dir "$OUT_DIR" --prefix deep_<dataset> --seeds 0 1 2
#   Do not put --stage, --shadow-ids or --out in DEEP_ARGS for staged runs; the
#   script sets them. Set SEEDS for staged runs; STAGE_PLAN without SEEDS is an error.
set -uo pipefail
colab() { command colab ${COLAB_AUTH:+--auth "$COLAB_AUTH"} "$@"; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="${SESSION:-deep-unlearn-$(date -u +%Y%m%d-%H%M%S)}"
DEEP_ARGS="${DEEP_ARGS:---dataset cifar10 --real-twins --seeds 0 1 2}"
OUT_DIR="${OUT_DIR:-$PWD/results}"
POLL="${POLL:-300}"
SEEDS="${SEEDS:-}"
STAGE_PLAN="${STAGE_PLAN:-}"
DATASET=cifar10; prev=""
for tok in $DEEP_ARGS; do [ "$prev" = "--dataset" ] && DATASET="$tok"; prev="$tok"; done
mkdir -p "$OUT_DIR"

# Validate the plan before any session starts.
SPECS=()
if [ -n "$STAGE_PLAN" ]; then
  if [ -z "$SEEDS" ]; then echo "STAGE_PLAN needs SEEDS" >&2; exit 1; fi
  IFS='|' read -r -a SPECS <<< "$STAGE_PLAN"
  for i in "${!SPECS[@]}"; do
    SPECS[$i]="$(printf '%s' "${SPECS[$i]}" | xargs)"
    case "${SPECS[$i]}" in
      targets) ;;
      shadows:*[0-9]*) ids="${SPECS[$i]#shadows:}"; [[ "$ids" =~ ^[0-9\ ]+$ ]] || { echo "bad spec: ${SPECS[$i]}" >&2; exit 1; } ;;
      *) echo "bad STAGE_PLAN spec '${SPECS[$i]}' (use targets or shadows:<ids>)" >&2; exit 1 ;;
    esac
  done
fi

# DEEP_ARGS without the options this script sets per session.
base_args() {
  local out="" skip=0 tok
  for tok in $DEEP_ARGS; do
    if [ "$skip" = 1 ] && [[ "$tok" != --* ]]; then continue; fi
    skip=0
    case "$tok" in
      --seeds|--out|--stage|--shadow-ids) skip=1; continue ;;
    esac
    out="$out $tok"
  done
  printf '%s' "${out# }"
}

# run_session SESSION SEED STAGE IDS
#   SEED empty: single session with DEEP_ARGS as given.
#   STAGE empty: the whole seed, as before. STAGE is targets or shadows; IDS are the
#   shadow ids for shadows.
# Returns 0 when the job finished and its outputs were copied, 1 on setup failure,
# 2 when the session disappeared.
run_session() {
  local S="$1" seed="$2" stage="$3" ids="$4" tag="" args STATUS rc out nf=0 p
  local -a LIVE=() FINAL=()   # "remote|local" pairs: copied while polling, and at the end
  local out_r log_r log_l rev_r rev_l
  if [ -n "$seed" ]; then
    tag="_s$seed"
    args="$(base_args) --seeds $seed"
  else
    args="$DEEP_ARGS"
  fi

  if [ -z "$stage" ]; then
    out_r="/content/deep_${DATASET}${tag}.csv"
    log_r="/content/run_${DATASET}${tag}.log"; log_l="$OUT_DIR/run_${DATASET}${tag}.log"
    rev_r="/content/deep_${DATASET}${tag}_reveal.json"; rev_l="$OUT_DIR/deep_${DATASET}${tag}_reveal.json"
    LIVE=("/content/deep_${DATASET}${tag}.csv|$OUT_DIR/deep_${DATASET}${tag}.csv" "$log_r|$log_l")
    FINAL=("$rev_r|$rev_l")
    args="$args --out $out_r"
  else
    # The harness names its files from the --out prefix (no extension, no seed).
    local pre_r="/content/deep_${DATASET}" tg
    if [ "$stage" = targets ]; then tg="targets"; args="$args --stage targets"
    else tg="shadows_${ids// /_}"; args="$args --stage shadows --shadow-ids $ids"; fi
    out_r="$pre_r.csv"
    args="$args --out $out_r"
    log_r="/content/run_${DATASET}_s${seed}_${tg}.log"; log_l="$OUT_DIR/run_${DATASET}_s${seed}_${tg}.log"
    local base_r="${pre_r}_s${seed}_${tg}" base_l="$OUT_DIR/deep_${DATASET}_s${seed}_${tg}"
    rev_r="${base_r}_reveal.json"; rev_l="${base_l}_reveal.json"
    if [ "$stage" = targets ]; then
      LIVE=("${base_r}.csv|${base_l}.csv" "${base_r}_phi.npz|${base_l}_phi.npz" "$log_r|$log_l")
    else
      LIVE=("${base_r}.csv|${base_l}.csv" "${base_r}.npz|${base_l}.npz" "$log_r|$log_l")
    fi
    FINAL=("$rev_r|$rev_l")
  fi
  echo "session: $S${seed:+ (seed $seed)}${stage:+ stage $stage${ids:+ ids $ids}}"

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
  copy_pairs() { # copy "remote|local" pairs back
    for p in "$@"; do timeout 300 colab download -s "$S" "${p%%|*}" "${p#*|}" >/dev/null 2>&1 || true; done
  }
  while true; do
    sleep "$POLL"
    out="$(timeout 240 colab exec -s "$S" --timeout 120 -f "$STATUS" 2>&1)"; rc=$?
    if [ "$rc" -ne 0 ]; then
      if printf '%s' "$out" | grep -qi "not found"; then nf=$((nf + 1)); else nf=0; fi
      if [ "$nf" -ge 3 ]; then
        echo "$(date -u +%H:%M:%S) session $S not found 3 times in a row; abandoning ${seed:+seed $seed}${stage:+ stage $stage}; no further downloads" | tee -a "$log_l"
        rm -f "$STATUS"
        return 2
      fi
      echo "poll failed (will retry)"; continue
    fi
    nf=0
    echo "---- $(date -u +%H:%M:%S) ${seed:+seed $seed}${stage:+ stage $stage}"; echo "$out" | cut -c1-200
    copy_pairs "${LIVE[@]}"
    if echo "$out" | grep -q "^EXIT="; then break; fi
  done
  copy_pairs "${LIVE[@]}" "${FINAL[@]}"
  rm -f "$STATUS"
  colab stop -s "$S" >/dev/null 2>&1 || true
  # Pass on the script's own exit code: a finished session is not a finished run.
  local xc; xc=$(echo "$out" | grep -o "^EXIT=[0-9]*" | tail -1 | cut -d= -f2)
  [ "${xc:-0}" = 0 ] || return 3
  return 0
}

if [ -n "$STAGE_PLAN" ]; then
  summary=""
  for s in $SEEDS; do
    for spec in "${SPECS[@]}"; do
      stage="${spec%%:*}"; ids=""
      [ "$stage" = shadows ] && ids="${spec#shadows:}"
      slug="$stage"; [ -n "$ids" ] && slug="shadows-${ids// /-}"
      rc=0; run_session "${SESSION}-s$s-$slug" "$s" "$stage" "$ids" || rc=$?
      case "$rc" in
        0) summary="$summary seed $s $slug: done;" ;;
        2) summary="$summary seed $s $slug: session lost;" ;;
        3) summary="$summary seed $s $slug: script failed;" ;;
        *) summary="$summary seed $s $slug: setup failed;" ;;
      esac
      echo "seed $s $slug finished with status $rc"
    done
  done
  echo "summary:${summary}"
  echo "done; outputs in $OUT_DIR"
elif [ -z "$SEEDS" ]; then
  run_session "$SESSION" "" "" "" || exit 1
  echo "done; outputs in $OUT_DIR"
else
  summary=""
  for s in $SEEDS; do
    rc=0; run_session "${SESSION}-s$s" "$s" "" "" || rc=$?
    case "$rc" in
      0) summary="$summary seed $s: done;" ;;
      2) summary="$summary seed $s: session lost;" ;;
      3) summary="$summary seed $s: script failed;" ;;
      *) summary="$summary seed $s: setup failed;" ;;
    esac
    echo "seed $s finished with status $rc"
  done
  echo "summary:${summary}"
  echo "done; outputs in $OUT_DIR"
fi
