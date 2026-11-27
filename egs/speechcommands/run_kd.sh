#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -n 1
#SBATCH --mem=48000
#SBATCH --job-name="kd-full"          # Job name for the SLURM cluster
#SBATCH --output=./log_kd_v1_100_%j.txt # Output log file pattern

set -x
export TORCH_HOME=../../pretrained_models

# --- STUDENT & TEACHER CONFIGURATION ---
model=my_cnn          # V1 Student Model (Custom Lightweight CNN)
dataset=speechcommands

# TEACHER CHECKPOINT PATH (AST Model)
teacher_checkpoint=./exp/test-speechcommands-f10-t10-pTrue-b32-lr2.5e-4-decoupe/models/best_audio_model.pth

# --- TRAINING HYPERPARAMETERS (Fair comparison baseline) ---
lr=0.001
epoch=100             # Matched to 100 Epochs for fair evaluation across versions
batch_size=64

imagenetpretrain=False
audiosetpretrain=False

# --- DATA AUGMENTATION ---
# Identical settings to baseline for consistent ablation study
freqm=24
timem=24
mixup=0.5

# --- DEDICATED EXPERIMENT DIRECTORY ---
# Distinct folder name to prevent overwriting previous baselines
exp_dir=./exp/kd-full-lr${lr}-b${batch_size}

if [ -d $exp_dir ]; then
  echo 'Experiment directory already exists.'
fi
mkdir -p $exp_dir

# --- MAIN EXECUTION COMMAND ---
# NOTE: Knowledge Distillation is enabled via '--kd_train True' and passing the teacher_path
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
--tstride 10 --fstride 10 --imagenet_pretrain $imagenetpretrain --audioset_pretrain $audiosetpretrain \
--num-workers 4 \
--kd_train True \
--teacher_path ${teacher_checkpoint} \
| tee $exp_dir/log.txt