#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -n 1
#SBATCH --job-name="kd-nocam"         # Job name for easy tracking in htop/squeue
#SBATCH --output=./log_kd-nocam_%j.txt

set -x
export TORCH_HOME=../../pretrained_models

# --- ABLATION STUDY: STUDENT MODEL CONFIGURATION (No CAM) ---
model=my_cnn_nocam     # QANet-Lite without the CAM (channel) branch
dataset=speechcommands
teacher_checkpoint=./exp/test-speechcommands-f10-t10-pTrue-b32-lr2.5e-4-decoupe/models/best_audio_model.pth   # same frozen AST teacher as run_kd.sh
imagenetpretrain=False  # Trained entirely from scratch, no ImageNet weights
audiosetpretrain=False  # No AudioSet pretraining
bal=none

# --- TRAINING HYPERPARAMETERS ---
# Strictly identical to the baseline 'my_cnn' to ensure a fair ablation study
lr=0.001                
epoch=100               
batch_size=64           

# --- DATA AUGMENTATION (SpecAugment) ---
# Strictly identical to the baseline model
freqm=24                
timem=24                
mixup=0.5               

fstride=10
tstride=10

dataset_mean=-6.845978
dataset_std=5.5654526
audio_length=128
noise=True

metrics=acc
loss=CE                 
warmup=False
lrscheduler_start=10    
lrscheduler_step=5
lrscheduler_decay=0.5

tr_data=./data/datafiles/speechcommand_train_data.json
val_data=./data/datafiles/speechcommand_valid_data.json
eval_data=./data/datafiles/speechcommand_eval_data.json

# --- OUTPUT DIRECTORY SETUP ---
# Dedicated directory to prevent overwriting the baseline experiment logs
exp_dir=./exp/kd-nocam-lr${lr}-b${batch_size}

if [ -d $exp_dir ]; then
  echo 'Experiment directory already exists.'
fi
mkdir -p $exp_dir

# Skip prep_sc.py execution as data is already pre-processed
# python ./prep_sc.py

# --- MAIN EXECUTION COMMAND ---
CUDA_CACHE_DISABLE=1 python -W ignore ../../src/run.py --model ${model} --dataset ${dataset} \
--data-train ${tr_data} --data-val ${val_data} --data-eval ${eval_data} --exp-dir $exp_dir \
--label-csv ./data/speechcommands_class_labels_indices.csv --n_class 35 \
--lr $lr --n-epochs ${epoch} --batch-size $batch_size --save_model True \
--freqm $freqm --timem $timem --mixup ${mixup} --bal ${bal} \
--dataset_mean ${dataset_mean} --dataset_std ${dataset_std} --audio_length ${audio_length} --noise ${noise} \
--metrics ${metrics} --loss ${loss} --warmup ${warmup} --lrscheduler_start ${lrscheduler_start} --lrscheduler_step ${lrscheduler_step} --lrscheduler_decay ${lrscheduler_decay} \
--tstride $tstride --fstride $fstride --imagenet_pretrain $imagenetpretrain --audioset_pretrain $audiosetpretrain \
--num-workers 4 \
--kd_train True \
--teacher_path ${teacher_checkpoint} \
| tee $exp_dir/log.txt