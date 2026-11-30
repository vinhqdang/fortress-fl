#!/usr/bin/env bash
# Run fl_unlearn_torch.py on a Google Colab T4 GPU with the google-colab-cli.
#
# One-time setup on the local machine:
#   pip install git+https://github.com/googlecolab/google-colab-cli
#   colab --help          # authenticate once as the CLI prompts
#
# Usage:
#   DEEP_ARGS="--dataset cifar10 --real-twins --seeds 0 1 2" bash experiments/deep/run_colab.sh
#   DEEP_ARGS="--dataset femnist --real-twins --store wave" bash experiments/deep/run_colab.sh
#
# Each run gets a unique session name (SESSION overrides it). The session is
# stopped on exit, including after a failure. Downloads happen before the stop.
#
# The CLI sends one script per `colab run`, and the harness is three files, so
# the session is created, the files are uploaded, and colab_entry.py is executed
# with DEEP_ARGS in its environment. The CSV and the reveal record are copied
# back to ./results/ after all seeds have finished. The CSV is also rewritten
# remotely after each seed. Remote paths are printed below.
#
# Check the flags against `colab <command> --help` if the CLI version changes.
# This wrapper follows the CLI help text. It has not been run against a live
# Colab session.
set -euo pipefail

# COLAB_AUTH=adc uses application-default credentials (colab --auth adc).
colab() { command colab ${COLAB_AUTH:+--auth "$COLAB_AUTH"} "$@"; }

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SESSION="${SESSION:-deep-unlearn-$(date -u +%Y%m%d-%H%M%S)}"
DEEP_ARGS="${DEEP_ARGS:---dataset cifar10 --real-twins --seeds 0 1 2}"
OUT_DIR="${OUT_DIR:-$PWD/results}"

# Dataset name for the CSV file name (value after --dataset, default cifar10).
DATASET=cifar10
prev=""
for tok in $DEEP_ARGS; do
  if [ "$prev" = "--dataset" ]; then DATASET="$tok"; fi
  prev="$tok"
done

trap 'colab stop -s "$SESSION" >/dev/null 2>&1 || true' EXIT

colab new --gpu T4 -s "$SESSION"

colab upload -s "$SESSION" "$HERE/fl_unlearn_torch.py" /content/fl_unlearn_torch.py
colab upload -s "$SESSION" "$HERE/colab_entry.py" /content/colab_entry.py
if [ -f "$HERE/deep_args.json" ]; then
  colab upload -s "$SESSION" "$HERE/deep_args.json" /content/deep_args.json
fi

# Run the entry point inside the session. DEEP_ARGS is passed as an environment
# variable, so it does not need to be quoted into the script path.
colab exec -s "$SESSION" --timeout 0 --env "DEEP_ARGS=$DEEP_ARGS" -f "$HERE/colab_entry.py"

mkdir -p "$OUT_DIR"
echo "remote CSV:    /content/deep_${DATASET}.csv"
echo "remote reveal: /content/deep_${DATASET}_reveal.json"
colab download -s "$SESSION" "/content/deep_${DATASET}.csv" "$OUT_DIR/deep_${DATASET}.csv"
colab download -s "$SESSION" "/content/deep_${DATASET}_reveal.json" "$OUT_DIR/deep_${DATASET}_reveal.json"
echo "CSV saved to $OUT_DIR/deep_${DATASET}.csv"
echo "reveal record saved to $OUT_DIR/deep_${DATASET}_reveal.json"
