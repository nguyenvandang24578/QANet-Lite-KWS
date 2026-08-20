#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH -n 1
#SBATCH --mem=48000
#SBATCH --job-name="cnn-sc"
#SBATCH --output=./log_cnn_%j.txt

set -x
export TORCH_HOME=../../pretrained_models

# --- STUDENT MODEL (CNN) CONFIGURATION ---
model=my_cnn            # Custom lightweight CNN architecture
dataset=speechcommands
imagenetpretrain=False  # Train entirely from scratch, no ImageNet weights
audiosetpretrain=False  # No AudioSet pretraining
bal=none

# --- TRAINING HYPERPARAMETERS ---
lr=0.001                # Higher learning rate for training from scratch
epoch=100               # Increased epochs for convergence (lightweight CNN iterates faster)
batch_size=64           # Larger batch size is feasible due to smaller model footprint

# --- DATA AUGMENTATION (SpecAugment) ---
# Reduced masking parameters to ease the learning curve for the scratch model
freqm=24                
timem=24                
mixup=0.5               # Moderate mixup probability

fstride=10
tstride=10

dataset_mean=-6.845978
dataset_std=5.5654526
audio_length=128
noise=True

metrics=acc
loss=CE                 # CrossEntropy is optimal for single-label multiclass classification
warmup=False
lrscheduler_start=10    # Delay learning rate decay onset to allow initial settling
lrscheduler_step=5
lrscheduler_decay=0.5

tr_data=./data/datafiles/speechcommand_train_data.json
val_data=./data/datafiles/speechcommand_valid_data.json
eval_data=./data/datafiles/speechcommand_eval_data.json

# --- OUTPUT DIRECTORY SETUP ---
# Dedicated directory to prevent overwriting other experiment logs
exp_dir=./exp/student-cnn-baseline-lr${lr}-b${batch_size}

if [ -d $exp_dir ]; then
  echo 'Experiment directory already exists.'
fi
mkdir -p $exp_dir

# Skip prep_sc.py execution as data is already pre-processed
# python ./prep_sc.py

# --- MAIN EXECUTION COMMAND ---
# Note: Using 'tee' to log output to file while maintaining tqdm visibility in the console
CUDA_CACHE_DISABLE=1 python -W ignore ../../src/run.py --model ${model} --dataset ${dataset} \
--data-train ${tr_data} --data-val ${val_data} --data-eval ${eval_data} --exp-dir $exp_dir \
--label-csv ./data/speechcommands_class_labels_indices.csv --n_class 35 \
--lr $lr --n-epochs ${epoch} --batch-size $batch_size --save_model True \
--freqm $freqm --timem $timem --mixup ${mixup} --bal ${bal} \
--dataset_mean ${dataset_mean} --dataset_std ${dataset_std} --audio_length ${audio_length} --noise ${noise} \
--metrics ${metrics} --loss ${loss} --warmup ${warmup} --lrscheduler_start ${lrscheduler_start} --lrscheduler_step ${lrscheduler_step} --lrscheduler_decay ${lrscheduler_decay} \
--tstride $tstride --fstride $fstride --imagenet_pretrain $imagenetpretrain --audioset_pretrain $audiosetpretrain \
--num-workers 4 | tee $exp_dir/log.txt