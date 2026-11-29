#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -n 1
#SBATCH --mem=48000
#SBATCH --job-name="ast-sc-ce"
#SBATCH --output=./log_ast_ce_%j.txt
#
# Train AST teacher with Cross-Entropy (CE) loss for single-label Speech Commands V2.
# Usage (from egs/speechcommands):
#   bash run_sc_ce.sh
# Optional overrides:
#   LR=1e-4 BATCH_SIZE=32 EPOCHS=30 SEED=0 bash run_sc_ce.sh

set -e
cd "$(dirname "$0")"
export TORCH_HOME=../../pretrained_models

model=ast
dataset=speechcommands
imagenetpretrain=True
audiosetpretrain=False
bal=none

lr=${LR:-1e-4}
epoch=${EPOCHS:-30}
batch_size=${BATCH_SIZE:-32}
seed=${SEED:-0}

freqm=48
timem=48
mixup=0.6
fstride=10
tstride=10

dataset_mean=-6.845978
dataset_std=5.5654526
audio_length=128
noise=True

metrics=acc
loss=CE
warmup=True
lrscheduler_start=5
lrscheduler_step=1
lrscheduler_decay=0.85

tr_data=./data/datafiles/speechcommand_train_data.json
val_data=./data/datafiles/speechcommand_valid_data.json
eval_data=./data/datafiles/speechcommand_eval_data.json
exp_dir=./exp/ast-teacher-ce-f${fstride}-t${tstride}-b${batch_size}-lr${lr}

if [ -f "$exp_dir/models/best_audio_model.pth" ] && [ -f "$exp_dir/eval_result.csv" ]; then
  echo "CE Teacher already finished at $exp_dir - remove it manually to retrain."
  exit 0
fi
mkdir -p "$exp_dir"

if [ ! -f "$tr_data" ]; then
  python ./prep_sc.py
fi

CUDA_CACHE_DISABLE=1 python -W ignore ../../src/run.py --model ${model} --dataset ${dataset} \
--data-train ${tr_data} --data-val ${val_data} --data-eval ${eval_data} --exp-dir ${exp_dir} \
--label-csv ./data/speechcommands_class_labels_indices.csv --n_class 35 \
--lr ${lr} --n-epochs ${epoch} --batch-size ${batch_size} --save_model True \
--freqm ${freqm} --timem ${timem} --mixup ${mixup} --bal ${bal} \
--dataset_mean ${dataset_mean} --dataset_std ${dataset_std} --audio_length ${audio_length} --noise ${noise} \
--metrics ${metrics} --loss ${loss} --warmup ${warmup} \
--lrscheduler_start ${lrscheduler_start} --lrscheduler_step ${lrscheduler_step} --lrscheduler_decay ${lrscheduler_decay} \
--tstride ${tstride} --fstride ${fstride} --imagenet_pretrain ${imagenetpretrain} --audioset_pretrain ${audiosetpretrain} \
--num-workers 4 --seed ${seed} \
| tee "${exp_dir}/log.txt"

# Clean up per-epoch checkpoints (~348 MB each) once best_audio_model.pth is saved
if [ -f "${exp_dir}/models/best_audio_model.pth" ]; then
  rm -f "${exp_dir}"/models/audio_model.*.pth "${exp_dir}"/models/optim_state.*.pth
  echo "Cleaned up intermediate epoch checkpoints. Kept best_audio_model.pth."
  python check_teacher.py --teacher_path "${exp_dir}/models/best_audio_model.pth" --temps 1.0 2.0 3.0 4.0
fi
