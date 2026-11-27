#!/bin/bash
# All QANet-Lite v2 experiments for the paper (Tables I-III), 3 seeds each:
#   scratch full model, KD full model, KD w/o {CAM, Local, Time, Freq}
# = 6 configs x 3 seeds = 18 runs. Finished runs are skipped, so the script
# can be restarted safely. Pass seeds as arguments to override, e.g.
#   bash run_v2_all.sh 0          (single seed, 6 runs)
cd "$(dirname "$0")"
SEEDS=${@:-0 1 2}

for seed in $SEEDS; do
  bash run_v2.sh qanet_v2 False $seed
  for m in qanet_v2 qanet_v2_nocam qanet_v2_nolocal qanet_v2_notime qanet_v2_nofreq; do
    bash run_v2.sh $m True $seed
  done
done

python3 summarize_v2.py
