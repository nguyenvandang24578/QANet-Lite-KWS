#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -n 1
#SBATCH --mem=48000
#SBATCH --job-name="bench-sc"
#SBATCH --output=./log_bench_%j.txt

set -x
export TORCH_HOME=../../pretrained_models

# --- SELECT BENCHMARK MODEL ---
# Uncomment the desired model to run
# model=resnet18
model=resnet18

dataset=speechcommands
# Use ImageNet pretraining for fair comparison and fast convergence
imagenetpretrain=True
audiosetpretrain=False

# --- TRAINING CONFIGURATION ---
lr=0.001
epoch=35              # 35 epochs are sufficient for benchmark convergence
batch_size=64

# Moderate SpecAugment masking for 2D models
freqm=24
timem=24
mixup=0.5

# Save results in a dedicated benchmark directory
exp_dir=./exp/benchmark-${model}-lr${lr}-b${batch_size}

if [ -d $exp_dir ]; then
  echo 'exp exist'
fi
mkdir -p $exp_dir

# --- EXECUTION COMMAND ---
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
--kd_train False \
| tee $exp_dir/log.txt