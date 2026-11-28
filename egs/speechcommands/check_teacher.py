"""Sanity-check the AST teacher used for knowledge distillation.

Loads the teacher exactly as run.py does (strict=True) and reports its
accuracy on the validation and test sets with the current data pipeline.
The paper reports ~98.17% test accuracy for this teacher. A much lower value
means KD is distilling from a broken teacher.

Usage (from egs/speechcommands):
    python check_teacher.py
    python check_teacher.py --teacher_path <ckpt> --batch_size 32
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
import dataloader  # noqa: E402
import models      # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--teacher_path', default='./exp/test-speechcommands-f10-t10-pTrue-b32-lr2.5e-4-decoupe/models/best_audio_model.pth')
p.add_argument('--data_val', default='./data/datafiles/speechcommand_valid_data.json')
p.add_argument('--data_eval', default='./data/datafiles/speechcommand_eval_data.json')
p.add_argument('--label_csv', default='./data/speechcommands_class_labels_indices.csv')
p.add_argument('--n_class', type=int, default=35)
p.add_argument('--batch_size', type=int, default=64)
p.add_argument('--num_workers', type=int, default=4)
p.add_argument('--temps', type=float, nargs='+', default=[1.0, 2.0, 3.0, 4.0],
               help='temperatures at which to report the softness of the teacher targets')
p.add_argument('--ls', action='store_true',
               help='also report soft targets after logit standardization (KD_LS=1)')
args = p.parse_args()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
teacher = models.ASTModel(label_dim=args.n_class, fstride=10, tstride=10, input_fdim=128,
                          input_tdim=128, imagenet_pretrain=False, audioset_pretrain=False,
                          model_size='base384')
sd = torch.load(args.teacher_path, map_location='cpu')
sd = {(k[7:] if k.startswith('module.') else k): v for k, v in sd.items()}
teacher.load_state_dict(sd, strict=True)
teacher = teacher.to(device).eval()

conf = {'num_mel_bins': 128, 'target_length': 128, 'freqm': 0, 'timem': 0, 'mixup': 0,
        'dataset': 'speechcommands', 'mode': 'evaluation', 'mean': -6.845978,
        'std': 5.5654526, 'noise': False}

for name, path in [('validation', args.data_val), ('test', args.data_eval)]:
    ds = dataloader.AudiosetDataset(path, label_csv=args.label_csv, audio_conf=conf)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                                         num_workers=args.num_workers, pin_memory=True)
    correct = total = 0
    modes = ['raw'] + (['ls'] if args.ls else [])
    entropies = {(m, t): [] for m in modes for t in args.temps}
    top1 = {(m, t): [] for m in modes for t in args.temps}
    with torch.no_grad():
        for x, y in loader:
            logits = teacher(x.to(device)).float()
            correct += (logits.argmax(1).cpu() == y.argmax(1)).sum().item()
            total += y.shape[0]
            for m in modes:
                z = logits if m == 'raw' else (logits - logits.mean(1, keepdim=True)) / (logits.std(1, keepdim=True) + 1e-7)
                for t in args.temps:
                    prob = torch.softmax(z / t, dim=1)
                    entropies[(m, t)].append(-(prob * prob.clamp_min(1e-12).log()).sum(1).cpu())
                    top1[(m, t)].append(prob.max(1).values.cpu())
    print(f"[teacher] {name:<10} accuracy: {100.0 * correct / total:.2f}%  (n={total}; accuracy does not depend on T)")
    for m in modes:
        label = 'raw logits' if m == 'raw' else 'standardized (KD_LS=1)'
        print(f"          -- {label}")
        for t in args.temps:
            print(f"          T={t:<4g} soft targets: mean entropy {torch.cat(entropies[(m, t)]).mean():.3f} nats "
                  f"(max {np.log(args.n_class):.3f}), mean top-1 prob {torch.cat(top1[(m, t)]).mean():.3f}")
