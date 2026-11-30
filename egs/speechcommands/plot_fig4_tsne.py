"""Fig. 4 - t-SNE of QANet-Lite penultimate features for a few keywords.

Run from egs/speechcommands (needs the test set and a trained checkpoint):

    python plot_fig4_tsne.py \
        --ckpt exp/v2-kd-qanet_v2_s2-s0-tce-a0.5-T2.0-cosine/models/best_audio_model.pth \
        --model qanet_v2_s2

Writes fig4_tsne.pdf / fig4_tsne.png. Features are the pooled 96-d vector that
feeds the classifier (QANetLiteV2.forward_features).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src'))
import dataloader                                   # noqa: E402
from models.qanet_v2 import V2_MODELS               # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--ckpt', required=True)
p.add_argument('--model', default='qanet_v2_s2', choices=sorted(V2_MODELS))
p.add_argument('--data', default='./data/datafiles/speechcommand_eval_data.json')
p.add_argument('--label_csv', default='./data/speechcommands_class_labels_indices.csv')
p.add_argument('--keywords', nargs='+', default=['go', 'yes', 'stop', 'right', 'on'])
p.add_argument('--per_class', type=int, default=150)
p.add_argument('--perplexity', type=float, default=30.0)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--out', default='fig4_tsne')
p.add_argument('--cluster_labels', action='store_true', help='write each keyword in the middle of its cluster')
args = p.parse_args()

rng = np.random.default_rng(args.seed)

# ---- pick test clips per keyword (from the json, without decoding audio) ----
mid2name = {}
with open(args.label_csv) as f:
    for row in csv.DictReader(f):
        mid2name[row['mid']] = row['display_name'].strip().strip('"').lower()
data = json.load(open(args.data))['data']
indices = []
for kw in args.keywords:
    idx = [i for i, d in enumerate(data) if mid2name.get(d['labels']) == kw.lower()]
    if not idx:
        sys.exit(f"keyword '{kw}' not found in {args.label_csv}")
    take = rng.choice(idx, size=min(args.per_class, len(idx)), replace=False)
    indices += [(int(i), kw) for i in take]

conf = {'num_mel_bins': 128, 'target_length': 128, 'freqm': 0, 'timem': 0, 'mixup': 0,
        'dataset': 'speechcommands', 'mode': 'evaluation', 'mean': -6.845978,
        'std': 5.5654526, 'noise': False}
ds = dataloader.AudiosetDataset(args.data, label_csv=args.label_csv, audio_conf=conf)

# ---- model + features ----
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = V2_MODELS[args.model](label_dim=35)
sd = torch.load(args.ckpt, map_location='cpu')
model.load_state_dict({k.replace('module.', ''): v for k, v in sd.items()}, strict=True)
model = model.to(device).eval()

feats, labels, correct = [], [], 0
with torch.no_grad():
    for i, kw in indices:
        x, y = ds[i]
        f = model.forward_features(x.unsqueeze(0).to(device))
        correct += int(model.head(f).argmax(1).item() == y.argmax().item())
        feats.append(f.squeeze(0).cpu().numpy())
        labels.append(kw)
feats = np.stack(feats)
print(f"{len(feats)} clips, feature dim {feats.shape[1]}, accuracy on these clips {100 * correct / len(feats):.2f}%")

from sklearn.manifold import TSNE                   # noqa: E402
# learning_rate='auto' only exists in scikit-learn >= 1.2; compute the same value by hand
# (max(N / early_exaggeration / 4, 50)) so the script also runs on older versions.
lr = max(len(feats) / 12.0 / 4.0, 50.0)
emb = TSNE(n_components=2, perplexity=min(args.perplexity, len(feats) - 1), init='pca',
           learning_rate=lr, random_state=args.seed).fit_transform(feats.astype(np.float64))

# ---- plot ----
import matplotlib                                   # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                     # noqa: E402

# identity = colour + marker shape + a direct label at each cluster (never colour alone)
COLORS = ['#257de0', '#f47230', '#00b894', '#ee7fac', '#6a4ce2']
MARKERS = ['o', 's', '^', 'D', 'v']
TEXT, GRID = '#191919', '#e6e6e6'
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans',
                     'axes.edgecolor': '#bdbdbd', 'axes.linewidth': 0.8})
fig, ax = plt.subplots(figsize=(5.0, 3.8), dpi=300)
labels = np.array(labels)
for k, kw in enumerate(args.keywords):
    pts = emb[labels == kw]
    ax.scatter(pts[:, 0], pts[:, 1], s=14, marker=MARKERS[k % 5], color=COLORS[k % 5],
               alpha=0.75, edgecolor='white', linewidth=0.4, label=kw.capitalize(), zorder=2)
    if args.cluster_labels:                         # optional name in the middle of each cluster
        cx, cy = np.median(pts, axis=0)
        ax.annotate(kw.capitalize(), (cx, cy), fontsize=9, fontweight='bold', color=TEXT,
                    ha='center', va='center', zorder=4,
                    bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))
ax.set_xlabel('t-SNE dimension 1', color=TEXT)
ax.set_ylabel('t-SNE dimension 2', color=TEXT)
ax.set_title('t-SNE of QANet-Lite features', fontsize=10, color=TEXT, pad=8)
ax.grid(True, color=GRID, lw=0.6, zorder=0)
ax.tick_params(colors='#666666', labelsize=8)
for s in ('top', 'right'):
    ax.spines[s].set_visible(False)
leg = ax.legend(title='Keyword', fontsize=7.5, title_fontsize=8, loc='best', frameon=True,
                markerscale=1.4)
leg.get_frame().set_edgecolor('#d0d0d0')
fig.tight_layout()
fig.savefig(args.out + '.pdf', bbox_inches='tight')
fig.savefig(args.out + '.png', bbox_inches='tight', dpi=300)
print(f"saved {args.out}.pdf / .png")
