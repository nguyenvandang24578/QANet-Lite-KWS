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
    entropies = []
    with torch.no_grad():
        for x, y in loader:
            logits = teacher(x.to(device)).float()
            correct += (logits.argmax(1).cpu() == y.argmax(1)).sum().item()
            total += y.shape[0]
            prob = torch.softmax(logits / 3.0, dim=1)          # same temperature as KD
            entropies.append(-(prob * prob.clamp_min(1e-12).log()).sum(1).cpu())
    ent = torch.cat(entropies)
    print(f"[teacher] {name:<10} accuracy: {100.0 * correct / total:.2f}%  "
          f"(n={total}, mean softmax(T=3) entropy {ent.mean():.3f} nats, max possible {np.log(args.n_class):.3f})")
