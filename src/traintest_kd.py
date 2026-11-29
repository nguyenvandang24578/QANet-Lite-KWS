# -*- coding: utf-8 -*-
# @File    : traintest_kd.py
# @Description: Training script specifically tailored for Knowledge Distillation (KD)

import sys
import os
import datetime
sys.path.append(os.path.dirname(os.path.dirname(sys.path[0])))
from utilities import *
from utilities.losses import cross_entropy_with_targets, legacy_argmax_cross_entropy
from utilities.schedulers import build_lr_scheduler
import time
import torch
from torch import nn
import numpy as np
import pickle
from torch.cuda.amp import autocast, GradScaler
import torch.nn.functional as F
from tqdm import tqdm

def standardize_logits(z, eps=1e-7):
    """Logit standardization (Sun et al., CVPR 2024): per-sample z-score of the logits.
    Removes the scale/offset mismatch between a BCE-trained teacher and a CE-trained
    student so that only the *shape* of the logit vector is distilled."""
    z = z.float()
    return (z - z.mean(dim=1, keepdim=True)) / (z.std(dim=1, keepdim=True) + eps)


def train_kd(audio_model, teacher_model, train_loader, test_loader, args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print('Running Knowledge Distillation on ' + str(device))
    
    # --- 1. SETUP MODELS ---
    # Move both models to the target device (GPU/CPU)
    audio_model = audio_model.to(device)
    teacher_model = teacher_model.to(device)
    
    # CRITICAL: Teacher must always remain in Eval mode (Frozen, no weight updates)
    teacher_model.eval()
    # Student operates in Train mode
    audio_model.train()

    # Handle Multi-GPU environment
    if not isinstance(audio_model, nn.DataParallel):
        audio_model = nn.DataParallel(audio_model)
    if not isinstance(teacher_model, nn.DataParallel):
        teacher_model = nn.DataParallel(teacher_model)

    # --- 2. OPTIMIZER & SCHEDULER (For Student) ---
    trainables = [p for p in audio_model.parameters() if p.requires_grad]
    print('Total parameter number is : {:.3f} million'.format(sum(p.numel() for p in audio_model.parameters()) / 1e6))
    
    # Retain the original Optimizer configuration for consistency
    optimizer = torch.optim.Adam(trainables, args.lr, weight_decay=5e-7, betas=(0.95, 0.999))
    scheduler = build_lr_scheduler(optimizer, args)
    
    # --- 3. LOSS FUNCTION SETUP ---
    # Alpha: Balancing weight. 0.5 denotes 50% reliance on the Teacher and 50% on True Labels
    # Temperature (Temp): Softens the probability distribution. Higher temp = smoother distribution (reveals 'dark knowledge')
    alpha = getattr(args, 'kd_alpha', 0.5)   # weight of the distillation term
    temp = getattr(args, 'kd_temp', 3.0)     # softmax temperature
    
    use_ls = bool(getattr(args, 'kd_ls', False))
    print(f'KD Configuration: Alpha={alpha}, Temperature={temp}, LogitStandardization={use_ls}')
    if getattr(args, 'legacy_label_bug', False):
        print('WARNING: --legacy_label_bug is ON (Mixup labels collapse to class 0, as in the original code)')
    
    # Loss function for learning from the Teacher (Soft targets)
    distill_loss_fn = nn.KLDivLoss(reduction='batchmean')
    # Mark the supervised objective as CE for validation; preserve Mixup targets below.
    student_loss_fn = nn.CrossEntropyLoss()
    
    args.loss_fn = student_loss_fn # Save for the validation phase

    # --- 4. TRAINING LOOP ---
    scaler = GradScaler()
    global_step = 0
    best_acc = 0.0
    best_epoch = 0
    start_time = time.time()
    exp_dir = args.exp_dir
    
    result = np.zeros([args.n_epochs, 10]) # Array to store logging metrics

    for epoch in range(1, args.n_epochs + 1):
        audio_model.train()
        begin_time = time.time()  # Start epoch timer
        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter()
        end = time.time()
        
        print('---------------')
        print(datetime.datetime.now())
        print("current #epochs=%s, #steps=%s" % (epoch, global_step))
        
        pbar = tqdm(train_loader, unit="batch", ncols=100, leave=False)
        
        for i, (audio_input, labels) in enumerate(pbar):
            data_time.update(time.time() - end)
            
            # Load data
            audio_input = audio_input.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            # Warm-up learning rate (retaining original logic)
            if global_step <= 1000 and global_step % 50 == 0 and args.warmup == True:
                warm_lr = (global_step / 1000) * args.lr
                for param_group in optimizer.param_groups:
                    param_group['lr'] = warm_lr

            # --- A. TEACHER FORWARD (NO GRADIENTS) ---
            with torch.no_grad():
                with autocast():
                    # Teacher inference without tracking gradients to save VRAM and compute
                    teacher_output = teacher_model(audio_input)

            # --- B. STUDENT FORWARD ---
            optimizer.zero_grad()
            with autocast():
                student_output = audio_model(audio_input)

                # --- C. CALCULATE LOSS (KD CORE) ---
                
                # 1. Supervised loss: preserve one-hot or soft Mixup labels.
                if getattr(args, 'legacy_label_bug', False):   # reproduce original (buggy) Mixup labels
                    loss_supervised = legacy_argmax_cross_entropy(student_output, labels)
                else:
                    loss_supervised = cross_entropy_with_targets(student_output, labels)

                # 2. Soft Loss: Student vs Teacher (Distilled Knowledge)
                # KLDivLoss requirements: 
                #   - Input (Student): LogSoftmax
                #   - Target (Teacher): Softmax (Probabilities)
                s_logits = standardize_logits(student_output) if use_ls else student_output
                t_logits = standardize_logits(teacher_output) if use_ls else teacher_output
                loss_soft = distill_loss_fn(
                    F.log_softmax(s_logits / temp, dim=1),
                    F.softmax(t_logits / temp, dim=1)
                ) * (temp * temp) # Multiply by T^2 to scale gradients appropriately

                # Total Loss combination
                loss = (1. - alpha) * loss_supervised + alpha * loss_soft

            # --- D. BACKPROPAGATION ---
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # Logging
            losses.update(loss.item(), audio_input.size(0))
            batch_time.update(time.time() - end)
            end = time.time()
            global_step += 1
            
            pbar.set_description(f"Epoch {epoch}")
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=optimizer.param_groups[0]['lr'])

        # --- 5. VALIDATION & SAVING ---
        print('\nstart validation')
        # Validate Student (we only evaluate the student's learned representations)
        stats, valid_loss = validate(audio_model, test_loader, args, epoch)

        acc = stats[0]['acc']
        mAUC = np.mean([stat['auc'] for stat in stats])
        
        print("acc: {:.6f}".format(acc))
        print("train_loss: {:.6f}".format(losses.avg))
        print("valid_loss: {:.6f}".format(valid_loss))

        # Save CSV logs
        # Format: [acc, mAUC, 0, 0, 0, train_loss, valid_loss, 0, 0, lr] (Maintain original format for compatibility)
        result[epoch-1, :] = [acc, mAUC, 0, 0, 0, losses.avg, valid_loss, 0, 0, optimizer.param_groups[0]['lr']]
        np.savetxt(exp_dir + '/result_kd.csv', result, delimiter=',')

        # Save Best Model
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch
            torch.save(audio_model.state_dict(), "%s/models/best_audio_model.pth" % (exp_dir))
            print(f"Found new best model: {best_acc:.4f} at epoch {epoch}")

        # Save only the latest checkpoint (overwritten each epoch) to avoid ~100 files per run
        torch.save(audio_model.state_dict(), "%s/models/student_kd_last.pth" % (exp_dir))

        scheduler.step()
        print('Epoch-{0} lr: {1}'.format(epoch, optimizer.param_groups[0]['lr']))
        
        finish_time = time.time()
        print('epoch {:d} training time: {:.3f}'.format(epoch, finish_time-begin_time))


def validate(audio_model, val_loader, args, epoch):
    """
    Validation function adapted for Student CNN (using CrossEntropy)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch_time = AverageMeter()
    
    if not isinstance(audio_model, nn.DataParallel):
        audio_model = nn.DataParallel(audio_model)
    audio_model = audio_model.to(device)
    audio_model.eval()

    end = time.time()
    A_predictions = []
    A_targets = []
    A_loss = []
    
    with torch.no_grad():
        for i, (audio_input, labels) in enumerate(val_loader):
            audio_input = audio_input.to(device)
            labels = labels.to(device) # Labels can be One-hot encoded or Indices

            # Compute output
            audio_output = audio_model(audio_input)
            
            # For Student CNN using CrossEntropy:
            # Output represents Logits -> Apply Softmax to get probabilities (required for AUC calculation)
            # Note: Accuracy only requires the argmax of logits, but we convert to probabilities 
            # to maintain compatibility with AST's calculate_stats function.
            predictions = torch.softmax(audio_output, dim=1)
            predictions = predictions.to('cpu').detach()

            A_predictions.append(predictions)
            A_targets.append(labels.to('cpu').detach())

            # Compute loss from logits, keeping the target distribution intact.
            loss = cross_entropy_with_targets(audio_output, labels)
            A_loss.append(loss.to('cpu').detach())

            batch_time.update(time.time() - end)
            end = time.time()

        audio_output = torch.cat(A_predictions)
        target = torch.cat(A_targets)
        loss = np.mean(A_loss)
        
        # calculate_stats is a built-in utility function from AST's utilities.py
        stats = calculate_stats(audio_output, target)

    return stats, loss
