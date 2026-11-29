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
#          | qanet_v2_s2 (stride-2 stem, variant B) | qanet_v2_wide | qanet_v2_fstride
# Example: bash run_v2.sh qanet_v2 True 0
set -e
export TORCH_HOME=../../pretrained_models

model=${1:?model name required}
kd=${2:?kd True|False required}
seed=${3:-0}
kd_alpha=${KD_ALPHA:-0.5}   # override: KD_ALPHA=0.3 bash run_v2.sh ...
kd_temp=${KD_TEMP:-3.0}     # override: KD_TEMP=1.0 bash run_v2.sh ...
lr_sched=${LR_SCHED:-multistep}   # override: LR_SCHED=cosine bash run_v2.sh ...
if [ "${KD_LS:-0}" == "1" ]; then kd_ls=True; else kd_ls=False; fi   # KD_LS=1: logit standardization
if [ "${WARMUP:-0}" == "1" ]; then warmup=True; else warmup=False; fi # WARMUP=1: 1000-step LR warmup
if [ "${LEGACY_BUG:-0}" == "1" ]; then legacy_bug=True; else legacy_bug=False; fi   # LEGACY_BUG=1: original Mixup label bug

bce_teacher=./exp/test-speechcommands-f10-t10-pTrue-b32-lr2.5e-4-decoupe/models/best_audio_model.pth
ce_teacher=./exp/ast-teacher-ce-f10-t10-b32-lr1e-4/models/best_audio_model.pth
if [ "${TEACHER:-bce}" == "ce" ]; then
  default_teacher=$ce_teacher
else
  default_teacher=$bce_teacher
fi
teacher_checkpoint=${TEACHER_CKPT:-$default_teacher}
dataset=speechcommands
lr=0.001
epoch=${EPOCHS:-100}   # override: EPOCHS=150 (longer training) or EPOCHS=1 (smoke test)
batch_size=64
freqm=24
timem=24
mixup=0.5

if [ "$kd" == "True" ]; then tag=kd; else tag=scratch; fi
# v2 final = stride-1 stem (variant A). 'v2b-*' dirs are from the abandoned stride-2 default.
exp_dir=./exp/v2-${tag}-${model}-s${seed}
if [ "$kd" == "True" ] && [ "$teacher_checkpoint" != "$bce_teacher" ]; then exp_dir=${exp_dir}-tce; fi
if [ "$kd" == "True" ] && { [ "$kd_alpha" != "0.5" ] || [ "$kd_temp" != "3.0" ]; }; then exp_dir=${exp_dir}-a${kd_alpha}-T${kd_temp}; fi
if [ "$kd" == "True" ] && [ "$kd_ls" == "True" ]; then exp_dir=${exp_dir}-ls; fi
if [ "$lr_sched" != "multistep" ]; then exp_dir=${exp_dir}-${lr_sched}; fi
if [ "$warmup" == "True" ]; then exp_dir=${exp_dir}-wu; fi
if [ "$legacy_bug" == "True" ]; then exp_dir=${exp_dir}-legacybug; fi
if [ "$epoch" -lt 100 ]; then
  exp_dir=./exp/smoke-${tag}-${model}-e${epoch}   # keep short smoke tests out of the results
elif [ "$epoch" -gt 100 ]; then
  exp_dir=${exp_dir}-e${epoch}
fi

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
--metrics acc --loss CE --warmup ${warmup} \
--lrscheduler_start 10 --lrscheduler_step 5 --lrscheduler_decay 0.5 \
--tstride 10 --fstride 10 --imagenet_pretrain False --audioset_pretrain False \
--num-workers 4 \
--seed ${seed} \
--kd_alpha ${kd_alpha} --kd_temp ${kd_temp} \
--lr_sched ${lr_sched} \
--kd_ls ${kd_ls} \
--legacy_label_bug ${legacy_bug} \
--kd_train ${kd} \
--teacher_path ${teacher_checkpoint} \
| tee $exp_dir/log.txt
