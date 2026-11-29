# -*- coding: utf-8 -*-
# @Time    : 6/11/21 12:57 AM
# @Author  : Yuan Gong
# @Affiliation  : Massachusetts Institute of Technology
# @Email   : yuangong@mit.edu
# @File    : run.py
# Modified by [Dao Tuan Dat Vo] in 2026 for the MicroKWS-Net project.

# Limit BLAS/OpenMP threads per process BEFORE numpy/torch are imported.
# Each DataLoader worker otherwise spawns one thread per CPU core; with several
# workers (and several runs) on many-core ARM machines such as DGX Spark /
# ASUS GX10 this oversubscribes the CPU and training appears to hang at step 0.
# setdefault: an explicit value exported in the shell still wins.
import os
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import random
import os
import ast
import pickle
import sys
import time
import torch
from torch.utils.data import WeightedRandomSampler
basepath = os.path.dirname(os.path.dirname(sys.path[0]))
sys.path.append(basepath) 
import dataloader
import models
import numpy as np
from traintest import train, validate

# --- IMPORT SPECIFIC MODELS ---
try:
    from traintest_kd import train_kd 
except ImportError:
    pass

# Manual import to ensure Python finds the classes
try:
    from models.my_cnn import MyCNN
except ImportError:
    pass

try:
    from models.my_cnn_v2 import MyCNN_V2
except ImportError:
    pass

try:
    from models.my_cnn import MyStudentCNN_nocam
except ImportError:
    pass
# Import model Ablation (NoLocal, NoTime, NoFreq)
try:
    from models.my_cnn import MyStudentCNN_nolocal, MyStudentCNN_notime, MyStudentCNN_nofreq
except ImportError:
    pass
# ---------------------------------------------

print("I am process %s, running on %s: starting (%s)" % (os.getpid(), os.uname()[1], time.asctime()))

parser = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument("--data-train", type=str, default='', help="training data json")
parser.add_argument("--data-val", type=str, default='', help="validation data json")
parser.add_argument("--data-eval", type=str, default='', help="evaluation data json")
parser.add_argument("--label-csv", type=str, default='', help="csv with class labels")
parser.add_argument("--n_class", type=int, default=527, help="number of classes")
parser.add_argument("--model", type=str, default='ast', help="the model used")
parser.add_argument("--dataset", type=str, default="audioset", help="the dataset used")

parser.add_argument("--exp-dir", type=str, default="", help="directory to dump experiments")
parser.add_argument('--lr', '--learning-rate', default=0.001, type=float, metavar='LR', help='initial learning rate')
parser.add_argument("--optim", type=str, default="adam", help="training optimizer", choices=["sgd", "adam"])
parser.add_argument('-b', '--batch-size', default=12, type=int, metavar='N', help='mini-batch size')
parser.add_argument('-w', '--num-workers', default=4, type=int, metavar='NW', help='# of workers for dataloading (default: 32)')
parser.add_argument("--n-epochs", type=int, default=1, help="number of maximum training epochs")
# not used in the formal experiments
parser.add_argument("--lr_patience", type=int, default=2, help="how many epoch to wait to reduce lr if mAP doesn't improve")

parser.add_argument("--n-print-steps", type=int, default=100, help="number of steps to print statistics")
parser.add_argument('--save_model', help='save the model or not', type=ast.literal_eval)

parser.add_argument('--freqm', help='frequency mask max length', type=int, default=0)
parser.add_argument('--timem', help='time mask max length', type=int, default=0)
parser.add_argument("--mixup", type=float, default=0, help="how many (0-1) samples need to be mixup during training")
parser.add_argument("--bal", type=str, default=None, help="use balanced sampling or not")
# the stride used in patch spliting, e.g., for patch size 16*16, a stride of 16 means no overlapping, a stride of 10 means overlap of 6.
parser.add_argument("--fstride", type=int, default=10, help="soft split freq stride, overlap=patch_size-stride")
parser.add_argument("--tstride", type=int, default=10, help="soft split time stride, overlap=patch_size-stride")
parser.add_argument('--imagenet_pretrain', help='if use ImageNet pretrained audio spectrogram transformer model', type=ast.literal_eval, default='True')
parser.add_argument('--audioset_pretrain', help='if use ImageNet and audioset pretrained audio spectrogram transformer model', type=ast.literal_eval, default='False')

parser.add_argument("--dataset_mean", type=float, default=-4.2677393, help="the dataset spectrogram mean")
parser.add_argument("--dataset_std", type=float, default=4.5689974, help="the dataset spectrogram std")
parser.add_argument("--audio_length", type=int, default=1024, help="the dataset spectrogram std")
parser.add_argument('--noise', help='if augment noise', type=ast.literal_eval, default='False')

parser.add_argument("--metrics", type=str, default=None, help="evaluation metrics", choices=["acc", "mAP"])
parser.add_argument("--loss", type=str, default=None, help="loss function", choices=["BCE", "CE"])
parser.add_argument('--warmup', help='if warmup the learning rate', type=ast.literal_eval, default='False')
parser.add_argument("--lrscheduler_start", type=int, default=2, help="which epoch to start reducing the learning rate")
parser.add_argument("--lrscheduler_step", type=int, default=1, help="how many epochs as step to reduce the learning rate")
parser.add_argument("--lrscheduler_decay", type=float, default=0.5, help="the learning rate decay rate at each step")

parser.add_argument('--wa', help='if weight averaging', type=ast.literal_eval, default='False')
parser.add_argument('--wa_start', type=int, default=1, help="which epoch to start weight averaging the checkpoint model")
parser.add_argument('--wa_end', type=int, default=5, help="which epoch to end weight averaging the checkpoint model")

# --- KD PARAMETERS (NEW) ---
parser.add_argument("--kd_train", type=ast.literal_eval, default='False', help="enable knowledge distillation training")
parser.add_argument("--teacher_path", type=str, default='', help="path to teacher checkpoint")
parser.add_argument("--seed", type=int, default=None, help="random seed (python/numpy/torch) for reproducible runs")
parser.add_argument("--kd_alpha", type=float, default=0.5, help="KD: weight of the distillation (soft) loss")
parser.add_argument("--kd_temp", type=float, default=3.0, help="KD: softmax temperature")
parser.add_argument("--kd_ls", type=ast.literal_eval, default=False, help="KD: logit standardization of teacher and student logits")
parser.add_argument("--legacy_label_bug", type=ast.literal_eval, default=False, help="REPRODUCE the original Mixup label bug (comparison runs only)")
parser.add_argument("--lr_sched", type=str, default="multistep", choices=["multistep", "cosine"], help="per-epoch LR schedule")

args = parser.parse_args()

if args.seed is not None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    print(f"Using random seed {args.seed}")

# --- DATA LOADER CONFIGURATION (Common for all models) ---
audio_conf = {'num_mel_bins': 128, 'target_length': args.audio_length, 'freqm': args.freqm, 'timem': args.timem, 'mixup': args.mixup, 'dataset': args.dataset, 'mode':'train', 'mean':args.dataset_mean, 'std':args.dataset_std,
              'noise':args.noise}
val_audio_conf = {'num_mel_bins': 128, 'target_length': args.audio_length, 'freqm': 0, 'timem': 0, 'mixup': 0, 'dataset': args.dataset, 'mode':'evaluation', 'mean':args.dataset_mean, 'std':args.dataset_std, 'noise':False}

if args.bal == 'bal':
    print('balanced sampler is being used')
    samples_weight = np.loadtxt(args.data_train[:-5]+'_weight.csv', delimiter=',')
    sampler = WeightedRandomSampler(samples_weight, len(samples_weight), replacement=True)
    train_loader = torch.utils.data.DataLoader(
        dataloader.AudiosetDataset(args.data_train, label_csv=args.label_csv, audio_conf=audio_conf),
        batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers, pin_memory=True)
else:
    print('balanced sampler is not used')
    train_loader = torch.utils.data.DataLoader(
        dataloader.AudiosetDataset(args.data_train, label_csv=args.label_csv, audio_conf=audio_conf),
        batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)

val_loader = torch.utils.data.DataLoader(
    dataloader.AudiosetDataset(args.data_val, label_csv=args.label_csv, audio_conf=val_audio_conf),
    batch_size=args.batch_size*2, shuffle=False, num_workers=args.num_workers, pin_memory=True)

# --- INITIALIZE MODEL ---

if args.model == 'ast':
    print('now train a audio spectrogram transformer model')
    audio_model = models.ASTModel(label_dim=args.n_class, fstride=args.fstride, tstride=args.tstride, input_fdim=128,
                                  input_tdim=args.audio_length, imagenet_pretrain=args.imagenet_pretrain,
                                  audioset_pretrain=args.audioset_pretrain, model_size='base384')

elif args.model == 'my_cnn':
    print('now train my student cnn model (V1)')
    # Your old V1 model (class MyCNN or MyCNN_ST depending on your naming)
    try:
        audio_model = MyCNN(num_classes=args.n_class)
    except NameError:
        # Fallback to the old calling method if you use models.MyStudentCNN
        audio_model = models.MyStudentCNN(label_dim=args.n_class, input_tdim=args.audio_length, input_fdim=128)

elif args.model == 'my_cnn_v2':
    print('now train my student cnn model v2 (Radar Architecture)')
    # --- [FIX 2] CALL CORRECT PARAMETERS FOR V2 ---
    # Model V2 only takes num_classes, it does NOT take input_tdim/fdim
    audio_model = MyCNN_V2(num_classes=args.n_class)

elif args.model == 'my_cnn_nocam':
    print('now train my student cnn model WITHOUT CAM (Ablation Study)')
    try:
        audio_model = MyStudentCNN_nocam(label_dim=args.n_class, input_tdim=args.audio_length, input_fdim=128)
    except NameError:
        audio_model = models.MyStudentCNN_nocam(label_dim=args.n_class, input_tdim=args.audio_length, input_fdim=128)

elif args.model == 'my_cnn_nolocal':
    print('now train my student cnn model WITHOUT Local branch (Ablation Study)')
    try:
        audio_model = MyStudentCNN_nolocal(label_dim=args.n_class, input_tdim=args.audio_length, input_fdim=128)
    except NameError:
        audio_model = models.MyStudentCNN_nolocal(label_dim=args.n_class, input_tdim=args.audio_length, input_fdim=128)

elif args.model == 'my_cnn_notime':
    print('now train my student cnn model WITHOUT Time branch (Ablation Study)')
    try:
        audio_model = MyStudentCNN_notime(label_dim=args.n_class, input_tdim=args.audio_length, input_fdim=128)
    except NameError:
        audio_model = models.MyStudentCNN_notime(label_dim=args.n_class, input_tdim=args.audio_length, input_fdim=128)

elif args.model == 'my_cnn_nofreq':
    print('now train my student cnn model WITHOUT Freq branch (Ablation Study)')
    try:
        audio_model = MyStudentCNN_nofreq(label_dim=args.n_class, input_tdim=args.audio_length, input_fdim=128)
    except NameError:
        audio_model = models.MyStudentCNN_nofreq(label_dim=args.n_class, input_tdim=args.audio_length, input_fdim=128)

# --- QANet-Lite v2 (full model + ablations, see src/models/qanet_v2.py) ---
elif args.model in models.V2_MODELS:
    print(f'now train QANet-Lite v2: {args.model}')
    audio_model = models.V2_MODELS[args.model](label_dim=args.n_class, input_tdim=args.audio_length, input_fdim=128)

# --- [NEW] BENCHMARK MODELS ---
elif args.model == 'resnet18':
    try:
        from models.benchmark_models import ResNet18Audio
    except ImportError:
        import torchvision.models as m
        import torch.nn as nn
        class ResNet18Audio(nn.Module):
            def __init__(self, label_dim=35, pretrained=True):
                super().__init__()
                weights = m.ResNet18_Weights.DEFAULT if pretrained else None
                self.model = m.resnet18(weights=weights)
                self.model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
                if pretrained:
                    with torch.no_grad():
                        self.model.conv1.weight.data = self.model.conv1.weight.data.mean(dim=1, keepdim=True) * 3
                self.model.fc = nn.Linear(512, label_dim)
            def forward(self, x):
                if x.ndim == 3: x = x.unsqueeze(1)
                return self.model(x)

    print('now train BENCHMARK: ResNet18')
    audio_model = ResNet18Audio(label_dim=args.n_class, pretrained=args.imagenet_pretrain)

elif args.model == 'mobilenetv2':
    try:
        from models.benchmark_models import MobileNetV2Audio
    except ImportError:
         import torchvision.models as m
         import torch.nn as nn
         class MobileNetV2Audio(nn.Module):
            def __init__(self, label_dim=35, pretrained=True):
                super().__init__()
                weights = m.MobileNet_V2_Weights.DEFAULT if pretrained else None
                self.model = m.mobilenet_v2(weights=weights)
                self.model.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
                if pretrained:
                    with torch.no_grad():
                        self.model.features[0][0].weight.data = self.model.features[0][0].weight.data.mean(dim=1, keepdim=True) * 3
                self.model.classifier[1] = nn.Linear(1280, label_dim)
            def forward(self, x):
                if x.ndim == 3: x = x.unsqueeze(1)
                return self.model(x)

    print('now train BENCHMARK: MobileNetV2')
    audio_model = MobileNetV2Audio(label_dim=args.n_class, pretrained=args.imagenet_pretrain)
# -----------------------------

if not os.path.exists(args.exp_dir):
    os.makedirs(args.exp_dir)
if not os.path.exists("%s/models" % args.exp_dir):
    os.makedirs("%s/models" % args.exp_dir)
with open("%s/args.pkl" % args.exp_dir, "wb") as f:
    pickle.dump(args, f)

print('Now starting training for {:d} epochs'.format(args.n_epochs))

# --- DECIDE TO RUN KD OR STANDARD TRAINING ---
if args.kd_train == True:
    print(">>> MODE: KNOWLEDGE DISTILLATION <<<")
    
    # 1. Load Teacher
    print(f"Loading Teacher from {args.teacher_path}")
    # Initialize Teacher (AST) identically to how the teacher was trained
    teacher_model = models.ASTModel(label_dim=args.n_class, fstride=10, tstride=10, input_fdim=128,
                                    input_tdim=args.audio_length, imagenet_pretrain=False,
                                    audioset_pretrain=False, model_size='base384')
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.isfile(args.teacher_path):
        raise FileNotFoundError(f"Teacher checkpoint not found: {args.teacher_path}")
    sd = torch.load(args.teacher_path, map_location=device)
    
    # Handle 'module.' key if the teacher was trained using DataParallel
    new_sd = {}
    for k, v in sd.items():
        if k.startswith("module."):
            new_sd[k[7:]] = v
        else:
            new_sd[k] = v
    # strict=True: a key mismatch must fail loudly instead of silently distilling from a random teacher
    teacher_model.load_state_dict(new_sd, strict=True)
    
    # 2. Call KD train function
    train_kd(audio_model, teacher_model, train_loader, val_loader, args)

else:
    print(">>> MODE: STANDARD TRAINING <<<")
    train(audio_model, train_loader, val_loader, args)
# -------------------------------------------

# for speechcommands dataset, evaluate the best model on validation set on the test set
if args.dataset == 'speechcommands':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # --- [FIX 3] ALWAYS LOAD BEST MODEL FOR EVAL ---
    # Always prioritize loading best_audio_model.pth whether it's standard train or KD
    best_path = args.exp_dir + '/models/best_audio_model.pth'
    
    # Only fallback to the last epoch model if the best model is not found
    if not os.path.exists(best_path):
        print(f"Warning: {best_path} not found. Trying epoch checkpoint...")
        if args.kd_train == True:
            best_path = args.exp_dir + '/models/student_kd_last.pth'
        else:
            best_path = args.exp_dir + f'/models/audio_model.{args.n_epochs}.pth'

    print(f"Loading best model for eval: {best_path}")
    if os.path.exists(best_path):
        sd = torch.load(best_path, map_location=device)
        
        # Handle DataParallel for Audio Model
        if not isinstance(audio_model, torch.nn.DataParallel):
            audio_model = torch.nn.DataParallel(audio_model)
        
        audio_model.load_state_dict(sd, strict=True)

        # best model on the validation set
        stats, _ = validate(audio_model, val_loader, args, 'valid_set')
        val_acc = stats[0]['acc']
        val_mAUC = np.mean([stat['auc'] for stat in stats])
        print('---------------evaluate on the validation set---------------')
        print("Accuracy: {:.6f}".format(val_acc))
        print("AUC: {:.6f}".format(val_mAUC))

        # test the model on the evaluation set
        eval_loader = torch.utils.data.DataLoader(
            dataloader.AudiosetDataset(args.data_eval, label_csv=args.label_csv, audio_conf=val_audio_conf),
            batch_size=args.batch_size*2, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        stats, _ = validate(audio_model, eval_loader, args, 'eval_set')
        eval_acc = stats[0]['acc']
        eval_mAUC = np.mean([stat['auc'] for stat in stats])
        print('---------------evaluate on the test set---------------')
        print("Accuracy: {:.6f}".format(eval_acc))
        print("AUC: {:.6f}".format(eval_mAUC))
        np.savetxt(args.exp_dir + '/eval_result.csv', [val_acc, val_mAUC, eval_acc, eval_mAUC])
    else:
        print("Error: No checkpoint found to evaluate!")