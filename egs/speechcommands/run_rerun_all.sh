#!/bin/bash
# Re-run every QANet-Lite experiment reported in the paper with the fixed
# Mixup loss (src/utilities/losses.py). The AST teacher is NOT retrained:
# it uses BCE on soft labels and was never affected by the bug.
#
# Usage (from egs/speechcommands):  bash run_rerun_all.sh
# Results: ./exp/<name>/eval_result.csv  -> [val_acc, val_auc, test_acc, test_auc]
set -e
cd "$(dirname "$0")"

TEACHER=./exp/test-speechcommands-f10-t10-pTrue-b32-lr2.5e-4-decoupe/models/best_audio_model.pth
if [ ! -f "$TEACHER" ]; then
  echo "Missing teacher checkpoint: $TEACHER (run ./run_sc.sh first)"; exit 1
fi

for s in run_cnn.sh run_kd.sh run_nocam.sh run_nolocal.sh run_notime.sh run_nofreq.sh; do
  echo "=================== $s ==================="
  bash "$s"
done

echo
echo "================ SUMMARY (test accuracy) ================"
for d in ./exp/scratch-full-* ./exp/kd-*; do
  [ -f "$d/eval_result.csv" ] || continue
  printf "%-40s %s\n" "$(basename "$d")" "$(sed -n 3p "$d/eval_result.csv")"
done
