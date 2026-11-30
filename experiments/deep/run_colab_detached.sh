#!/usr/bin/env bash
# Run the harness on a Colab GPU as a detached process and poll it.
# Long streaming `colab exec` calls can lose their connection; here the job is
# started with nohup on the VM, and short exec calls report progress and copy
# the CSV back after every poll. The VM is stopped only after the job ends;
# if this script is interrupted, re-run it with SESSION=<name> RESUME=1.
#
#   COLAB_AUTH=adc DEEP_ARGS="--dataset cifar10 --real-twins --seeds 0 1 2" \
#       bash experiments/deep/run_colab_detached.sh
set -uo pipefail
colab() { command colab ${COLAB_AUTH:+--auth "$COLAB_AUTH"} "$@"; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="${SESSION:-deep-unlearn-$(date -u +%Y%m%d-%H%M%S)}"
DEEP_ARGS="${DEEP_ARGS:---dataset cifar10 --real-twins --seeds 0 1 2}"
OUT_DIR="${OUT_DIR:-$PWD/results}"
POLL="${POLL:-300}"
DATASET=cifar10; prev=""
for tok in $DEEP_ARGS; do [ "$prev" = "--dataset" ] && DATASET="$tok"; prev="$tok"; done
CSV="/content/deep_${DATASET}.csv"; LOG="/content/run_${DATASET}.log"
mkdir -p "$OUT_DIR"
echo "session: $SESSION"

if [ -z "${RESUME:-}" ]; then
  colab new --gpu T4 -s "$SESSION" || exit 1
  colab upload -s "$SESSION" "$HERE/fl_unlearn_torch.py" /content/fl_unlearn_torch.py || exit 1
  colab upload -s "$SESSION" "$HERE/colab_entry.py" /content/colab_entry.py || exit 1
  START="$(mktemp)"
  cat > "$START" <<PY
import subprocess, os
env = dict(os.environ, DEEP_ARGS="$DEEP_ARGS --out $CSV", PYTHONUNBUFFERED="1")
p = subprocess.Popen("nohup python /content/colab_entry.py > $LOG 2>&1; echo EXIT=\$? >> $LOG",
                     shell=True, cwd="/content", env=env, start_new_session=True)
print("started", p.pid)
PY
  colab exec -s "$SESSION" --timeout 120 -f "$START" || exit 1
  rm -f "$START"
fi

STATUS="$(mktemp)"
cat > "$STATUS" <<PY
import re
t = open("$LOG", errors="replace").read().replace("\r", "\n")
lines = [l for l in t.splitlines() if l.strip() and "B/s]" not in l and "it/s]" not in l]
print("\n".join(lines[-6:]))
PY
while true; do
  sleep "$POLL"
  out="$(timeout 240 colab exec -s "$SESSION" --timeout 120 -f "$STATUS" 2>&1)" || { echo "poll failed (will retry)"; continue; }
  echo "---- $(date -u +%H:%M:%S)"; echo "$out" | cut -c1-200
  timeout 300 colab download -s "$SESSION" "$CSV" "$OUT_DIR/deep_${DATASET}.csv" >/dev/null 2>&1 || true
  if echo "$out" | grep -q "^EXIT="; then break; fi
done
colab download -s "$SESSION" "$LOG" "$OUT_DIR/run_${DATASET}.log" >/dev/null 2>&1 || true
colab download -s "$SESSION" "/content/deep_${DATASET}_reveal.json" "$OUT_DIR/deep_${DATASET}_reveal.json" >/dev/null 2>&1 || true
rm -f "$STATUS"
colab stop -s "$SESSION" >/dev/null 2>&1 || true
echo "done; outputs in $OUT_DIR"
