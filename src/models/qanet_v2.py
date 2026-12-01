"""
QANet-Lite v2 — Quad-Axial Lightweight Attention Network (revised).

Two main building blocks:
  * Dynamic Axial Fusion Block (DAFB): Local / Time / Frequency /
    Channel(CAM) branches fused by an input-dependent softmax router
    (QuadAxialBlock in v1).
  * Axis-Interactive Downsample (AID): stride-2 reduction with cross-axis
    gating between time and frequency (CrossAxisDownsample in v1,
    same computation).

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
  4. A light 3x3 conv stem (1 -> 16 channels, stride 1) before the first
     DAFB, so the Stage-1 router and CAM see 16 channels instead of the raw
     1-channel spectrogram (and the DW branches are not rank-1).
     Jetson Nano (ONNX Runtime, CUDA EP): 26.6 ms. A stride-2 stem
     (qanet_v2_s2) runs in 9.8 ms but KD no longer helps it, so the
     stride-1 stem is the default.
  5. One configurable block for all ablations (`branches=`), so the full
     model and every ablation share exactly the same code path.
"""
import torch
import torch.nn as nn

from .my_cnn import CAM

ALL_BRANCHES = ('local', 'time', 'freq', 'channel')


def _full_conv(in_ch, out_ch, kernel, padding):
    """Plain conv + BN + ReLU (one kernel launch; faster than DW+PW on small GPUs)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=kernel, padding=padding, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


def _dw_sep(in_ch, out_ch, kernel, padding):
    """Depthwise conv with an arbitrary kernel + pointwise conv + BN + ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size=kernel, padding=padding,
                  groups=in_ch, bias=False),
        nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class DynamicAxialFusionBlock(nn.Module):
    """Dynamic Axial Fusion Block (DAFB).

    Parallel axial branches fused by a per-sample softmax router.

    Args:
        in_ch, out_ch: channels.
        branches: subset of ('local', 'time', 'freq', 'channel').
        kt: kernel length along time (H axis), odd.
        kf: kernel length along frequency (W axis), odd.
        r: CAM reduction ratio.
    """

    def __init__(self, in_ch, out_ch, branches=ALL_BRANCHES, kt=5, kf=3, r=4, axial='dw'):
        super().__init__()
        branches = tuple(branches)
        unknown = set(branches) - set(ALL_BRANCHES)
        if unknown or not branches:
            raise ValueError(f"Invalid branches: {branches}")
        self.branch_names = branches

        safe_r = max(1, min(r, in_ch))
        if axial not in ('dw', 'full'):
            raise ValueError("axial must be 'dw' or 'full'")
        axial_conv = _dw_sep if axial == 'dw' else _full_conv
        builders = {
            'local':   lambda: _dw_sep(in_ch, out_ch, (3, 3), (1, 1)),
            'time':    lambda: axial_conv(in_ch, out_ch, (kt, 1), (kt // 2, 0)),
            'freq':    lambda: axial_conv(in_ch, out_ch, (1, kf), (0, kf // 2)),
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


class AxisInteractiveDownsample(nn.Module):
    """Axis-Interactive Downsample (AID).

    1. Depthwise-separable 3x3 conv, stride 2.
    2. Depthwise time conv (3x1) and frequency conv (1x3).
    3. Cross gating: the time path is modulated by a gate computed from the
       frequency path and vice versa.
    4. Fuse (1x1) + residual (max-pool + 1x1).
    Submodule names match v1's CrossAxisDownsample, so state_dicts are
    interchangeable.
    """

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2, padding=1,
                      groups=in_ch, bias=False),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        # H = time, W = frequency
        self.h_conv = nn.Sequential(   # along time
            nn.Conv2d(out_ch, out_ch, kernel_size=(3, 1), padding=(1, 0),
                      groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.w_conv = nn.Sequential(   # along frequency
            nn.Conv2d(out_ch, out_ch, kernel_size=(1, 3), padding=(0, 1),
                      groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.h_gate = nn.Sequential(   # per-time gate from the frequency path
            nn.AdaptiveAvgPool2d((None, 1)),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.w_gate = nn.Sequential(   # per-frequency gate from the time path
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.residual = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )

    def forward(self, x):
        d = self.down(x)
        h = self.h_conv(d)
        w = self.w_conv(d)
        h_out = h * self.h_gate(w)
        w_out = w * self.w_gate(h)
        return self.fuse(h_out + w_out) + self.residual(x)


class QANetLiteV2(nn.Module):
    """QANet-Lite v2. Input (B, T, F) or (B, 1, T, F) log-Mel fbank."""

    def __init__(self, label_dim=35, input_tdim=128, input_fdim=128,
                 imagenet_pretrain=False, branches=ALL_BRANCHES,
                 widths=(32, 64, 96), stem_ch=16, stem_stride=1, kt=5, kf=3,
                 axial='dw', dropout=0.3):
        """stem_ch=0 disables the stem; stem_stride=2 halves T and F before stage 1;
        axial='full' uses plain (kt x 1)/(1 x kf) convs instead of DW+PW."""
        super().__init__()
        if stem_ch > 0:
            self.stem = nn.Sequential(
                nn.Conv2d(1, stem_ch, kernel_size=3, stride=stem_stride, padding=1, bias=False),
                nn.BatchNorm2d(stem_ch),
                nn.ReLU(inplace=True),
            )
        else:
            self.stem = nn.Identity()
        stages, in_ch = [], (stem_ch if stem_ch > 0 else 1)
        for out_ch in widths:
            stages += [DynamicAxialFusionBlock(in_ch, out_ch, branches, kt=kt, kf=kf, axial=axial),
                       AxisInteractiveDownsample(out_ch, out_ch)]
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


def _variant(drop, stem_stride=1):
    keep = tuple(b for b in ALL_BRANCHES if b != drop)

    def build(label_dim=35, input_tdim=128, input_fdim=128, imagenet_pretrain=False, **kw):
        kw.setdefault('stem_stride', stem_stride)
        return QANetLiteV2(label_dim, input_tdim, input_fdim, imagenet_pretrain,
                           branches=keep, **kw)
    build.__name__ = f"QANetLiteV2{'_s2' if stem_stride == 2 else ''}_no{drop}"
    return build


# Ablation constructors (same signature as QANetLiteV2)
QANetLiteV2_nolocal = _variant('local')
QANetLiteV2_notime = _variant('time')
QANetLiteV2_nofreq = _variant('freq')
QANetLiteV2_nocam = _variant('channel')

def QANetLiteV2_wide(label_dim=35, input_tdim=128, input_fdim=128, imagenet_pretrain=False, **kw):
    """Wider stride-2 variant (48/96/128 channels, ~0.25M params, 12.0 ms on Nano)."""
    return QANetLiteV2(label_dim, input_tdim, input_fdim, imagenet_pretrain,
                       widths=(48, 96, 128), stem_stride=2, **kw)


def QANetLiteV2_s2(label_dim=35, input_tdim=128, input_fdim=128, imagenet_pretrain=False, **kw):
    """Stride-2 stem (variant B): 0.09 GFLOPs, 9.8 ms on Nano, but KD did not help it."""
    return QANetLiteV2(label_dim, input_tdim, input_fdim, imagenet_pretrain,
                       stem_stride=2, **kw)


def QANetLiteV2_fstride(label_dim=35, input_tdim=128, input_fdim=128, imagenet_pretrain=False, **kw):
    """Stem downsamples frequency only (stride (1, 2)): keeps full time resolution."""
    return QANetLiteV2(label_dim, input_tdim, input_fdim, imagenet_pretrain,
                       stem_stride=(1, 2), **kw)


V2_MODELS = {
    'qanet_v2': QANetLiteV2,
    'qanet_v2_fstride': QANetLiteV2_fstride,
    'qanet_v2_wide': QANetLiteV2_wide,
    'qanet_v2_s2': QANetLiteV2_s2,
    'qanet_v2_nolocal': QANetLiteV2_nolocal,
    'qanet_v2_notime': QANetLiteV2_notime,
    'qanet_v2_nofreq': QANetLiteV2_nofreq,
    'qanet_v2_nocam': QANetLiteV2_nocam,
    # Ablations of the stride-2 model (qanet_v2_s2): same branches removed, stride-2 stem
    'qanet_v2_s2_nolocal': _variant('local', stem_stride=2),
    'qanet_v2_s2_notime': _variant('time', stem_stride=2),
    'qanet_v2_s2_nofreq': _variant('freq', stem_stride=2),
    'qanet_v2_s2_nocam': _variant('channel', stem_stride=2),
}


if __name__ == "__main__":
    for name, ctor in V2_MODELS.items():
        m = ctor(label_dim=35)
        n = sum(p.numel() for p in m.parameters())
        out = m(torch.randn(2, 128, 128))
        print(f"{name:<18} params={n:>8,}  out={tuple(out.shape)}")
