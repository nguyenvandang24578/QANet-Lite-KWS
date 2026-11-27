"""
QANet-Lite v2 — Quad-Axial Lightweight Attention Network (revised).

Same design principles as v1 (my_cnn.MyStudentCNN):
  * QuadAxialBlock: Local / Time / Frequency / Channel(CAM) branches
    fused by an input-dependent softmax router.
  * CrossAxisDownsample: unchanged from v1.

Changes vs. v1:
  1. Axis convention made explicit and correct. Input is (B, 1, T, F):
     H = time, W = frequency. The Time branch now really convolves along
     time (kernel kt x 1) and the Frequency branch along frequency
     (kernel 1 x kf). In v1 the two kernels were attached to the wrong names.
  2. Time / Frequency branches are depthwise-separable (DW axial + PW),
     like the Local branch. In v1 they were full convolutions and held
     ~31% of all parameters.
  3. Longer temporal kernel (kt=5 by default) to widen the receptive
     field along time at almost no parameter cost.
  4. A light conv stem (1 -> stem_ch) before the first QuadAxialBlock, so
     the Stage-1 router and CAM see more than a single input channel.
  5. One configurable block for all ablations (`branches=`), so the full
     model and every ablation share exactly the same code path.
"""
import torch
import torch.nn as nn

from .my_cnn import CAM, CrossAxisDownsample

ALL_BRANCHES = ('local', 'time', 'freq', 'channel')


def _dw_sep(in_ch, out_ch, kernel, padding):
    """Depthwise conv with an arbitrary kernel + pointwise conv + BN + ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size=kernel, padding=padding,
                  groups=in_ch, bias=False),
        nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class QuadAxialBlockV2(nn.Module):
    """Parallel axial branches fused by a per-sample softmax router.

    Args:
        in_ch, out_ch: channels.
        branches: subset of ('local', 'time', 'freq', 'channel').
        kt: kernel length along time (H axis), odd.
        kf: kernel length along frequency (W axis), odd.
        r: CAM reduction ratio.
    """

    def __init__(self, in_ch, out_ch, branches=ALL_BRANCHES, kt=5, kf=3, r=4):
        super().__init__()
        branches = tuple(branches)
        unknown = set(branches) - set(ALL_BRANCHES)
        if unknown or not branches:
            raise ValueError(f"Invalid branches: {branches}")
        self.branch_names = branches

        safe_r = max(1, min(r, in_ch))
        builders = {
            'local':   lambda: _dw_sep(in_ch, out_ch, (3, 3), (1, 1)),
            'time':    lambda: _dw_sep(in_ch, out_ch, (kt, 1), (kt // 2, 0)),
            'freq':    lambda: _dw_sep(in_ch, out_ch, (1, kf), (0, kf // 2)),
            'channel': lambda: nn.Sequential(
                CAM(in_ch, r=safe_r),
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            ),
        }
        self.branches = nn.ModuleDict({b: builders[b]() for b in branches})

        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, len(branches), bias=True),
        )
        self.residual = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        ) if in_ch != out_ch else nn.Identity()

    def routing_weights(self, x):
        """(B, n_branches) softmax weights — handy for analysing the router."""
        return torch.softmax(self.router(x), dim=1)

    def forward(self, x):
        w = self.routing_weights(x)[:, :, None, None, None]          # (B, n, 1, 1, 1)
        feats = torch.stack([self.branches[b](x) for b in self.branch_names], dim=1)
        return (w * feats).sum(dim=1) + self.residual(x)


class QANetLiteV2(nn.Module):
    """QANet-Lite v2. Input (B, T, F) or (B, 1, T, F) log-Mel fbank."""

    def __init__(self, label_dim=35, input_tdim=128, input_fdim=128,
                 imagenet_pretrain=False, branches=ALL_BRANCHES,
                 widths=(32, 64, 96), stem_ch=16, kt=5, kf=3, dropout=0.3):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, stem_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.ReLU(inplace=True),
        )
        stages, in_ch = [], stem_ch
        for out_ch in widths:
            stages += [QuadAxialBlockV2(in_ch, out_ch, branches, kt=kt, kf=kf),
                       CrossAxisDownsample(out_ch, out_ch)]
            in_ch = out_ch
        self.stages = nn.Sequential(*stages)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_ch, label_dim))

    def forward_features(self, x):
        """Penultimate (pooled) features, e.g. for t-SNE."""
        if x.ndim == 3:
            x = x.unsqueeze(1)            # (B, 1, T, F): H = time, W = frequency
        return self.pool(self.stages(self.stem(x)))

    def forward(self, x):
        return self.head(self.forward_features(x))


def _variant(drop):
    keep = tuple(b for b in ALL_BRANCHES if b != drop)

    def build(label_dim=35, input_tdim=128, input_fdim=128, imagenet_pretrain=False, **kw):
        return QANetLiteV2(label_dim, input_tdim, input_fdim, imagenet_pretrain,
                           branches=keep, **kw)
    build.__name__ = f"QANetLiteV2_no{drop}"
    return build


# Ablation constructors (same signature as QANetLiteV2)
QANetLiteV2_nolocal = _variant('local')
QANetLiteV2_notime = _variant('time')
QANetLiteV2_nofreq = _variant('freq')
QANetLiteV2_nocam = _variant('channel')

V2_MODELS = {
    'qanet_v2': QANetLiteV2,
    'qanet_v2_nolocal': QANetLiteV2_nolocal,
    'qanet_v2_notime': QANetLiteV2_notime,
    'qanet_v2_nofreq': QANetLiteV2_nofreq,
    'qanet_v2_nocam': QANetLiteV2_nocam,
}


if __name__ == "__main__":
    for name, ctor in V2_MODELS.items():
        m = ctor(label_dim=35)
        n = sum(p.numel() for p in m.parameters())
        out = m(torch.randn(2, 128, 128))
        print(f"{name:<18} params={n:>8,}  out={tuple(out.shape)}")
