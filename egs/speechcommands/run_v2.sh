#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -n 1
#SBATCH --job-name="qanet-v2"
#SBATCH --output=./log_qanet_v2_%j.txt
#
# Train one QANet-Lite v2 configuration.
# Usage: bash run_v2.sh <model> <kd:True|False> [seed]
#   model: qanet_v2 | qanet_v2_nocam | qanet_v2_nolocal | qanet_v2_notime | qanet_v2_nofreq
#          | qanet_v2_wide (backup, wider) | qanet_v2_s1 (old stride-1 stem draft)
# Example: bash run_v2.sh qanet_v2 True 0
set -e
export TORCH_HOME=../../pretrained_models

model=${1:?model name required}
kd=${2:?kd True|False required}
seed=${3:-0}
kd_alpha=${KD_ALPHA:-0.5}   # override: KD_ALPHA=0.3 bash run_v2.sh ...
kd_temp=${KD_TEMP:-3.0}     # override: KD_TEMP=1.0 bash run_v2.sh ...

teacher_checkpoint=./exp/test-speechcommands-f10-t10-pTrue-b32-lr2.5e-4-decoupe/models/best_audio_model.pth
dataset=speechcommands
lr=0.001
epoch=${EPOCHS:-100}   # override for a quick smoke test: EPOCHS=1 bash run_v2.sh ...
batch_size=64
freqm=24
timem=24
mixup=0.5

if [ "$kd" == "True" ]; then tag=kd; else tag=scratch; fi
# 'v2b' = v2 with the stride-2 stem (final). Older 'v2-*' dirs came from the stride-1 draft.
exp_dir=./exp/v2b-${tag}-${model}-s${seed}
if [ "$kd" == "True" ] && { [ "$kd_alpha" != "0.5" ] || [ "$kd_temp" != "3.0" ]; }; then exp_dir=${exp_dir}-a${kd_alpha}-T${kd_temp}; fi
if [ "$epoch" != "100" ]; then exp_dir=./exp/smoke-${tag}-${model}-e${epoch}; fi   # keep smoke tests out of the results

if [ -f $exp_dir/eval_result.csv ]; then
  echo "Already finished: $exp_dir (delete it to re-run)"; exit 0
fi
mkdir -p $exp_dir

CUDA_CACHE_DISABLE=1 python -W ignore ../../src/run.py --model ${model} --dataset ${dataset} \
--data-train ./data/datafiles/speechcommand_train_data.json \
--data-val ./data/datafiles/speechcommand_valid_data.json \
--data-eval ./data/datafiles/speechcommand_eval_data.json \
--exp-dir $exp_dir \
--label-csv ./data/speechcommands_class_labels_indices.csv --n_class 35 \
--lr $lr --n-epochs ${epoch} --batch-size $batch_size --save_model True \
--freqm $freqm --timem $timem --mixup ${mixup} --bal none \
--dataset_mean -6.845978 --dataset_std 5.5654526 --audio_length 128 --noise True \
--metrics acc --loss CE --warmup False \
--lrscheduler_start 10 --lrscheduler_step 5 --lrscheduler_decay 0.5 \
--tstride 10 --fstride 10 --imagenet_pretrain False --audioset_pretrain False \
--num-workers 4 \
--seed ${seed} \
--kd_alpha ${kd_alpha} --kd_temp ${kd_temp} \
--kd_train ${kd} \
--teacher_path ${teacher_checkpoint} \
| tee $exp_dir/log.txt
