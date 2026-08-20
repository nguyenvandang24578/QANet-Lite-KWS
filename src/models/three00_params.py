import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# CAM - Channel Attention (giữ nguyên từ bản gốc)
# =====================================================================
class CAM(nn.Module):
    def __init__(self, channels, r):
        super(CAM, self).__init__()
        mid = max(1, channels // r)  # ← tránh chia ra 0
        self.linear = nn.Sequential(
            nn.Linear(channels, mid, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels, bias=True)
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        max_pool = F.adaptive_max_pool2d(x, 1).view(b, c)
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(b, c)
        linear_max = self.linear(max_pool).view(b, c, 1, 1)
        linear_avg = self.linear(avg_pool).view(b, c, 1, 1)
        return torch.sigmoid(linear_max + linear_avg) * x

# =====================================================================
# MODULE A: TriAxialBlock
# 3 nhánh song song (thời gian // tần số // kênh) → fuse → residual
# =====================================================================
class TriAxialBlock(nn.Module):
    def __init__(self, in_ch, out_ch, r=4):
        super(TriAxialBlock, self).__init__()

        # Nhánh 1: Trục thời gian (1×3)
        self.branch_time = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(1, 3), padding=(0, 1)),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # Nhánh 2: Trục tần số (3×1)
        self.branch_freq = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # Nhánh 3: Trục kênh (CAM + projection 1×1)
        self.branch_channel = nn.Sequential(
            CAM(in_ch, r),
            nn.Conv2d(in_ch, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # Fuse: concat 3 nhánh (out_ch×3) → ép lại out_ch
        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch * 3, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # Residual projection nếu số kênh thay đổi
        self.residual = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        t = self.branch_time(x)     # Đặc trưng theo thời gian
        f = self.branch_freq(x)     # Đặc trưng theo tần số
        c = self.branch_channel(x)  # Đặc trưng theo kênh

        # Fuse 3 nguồn thông tin
        fused = self.fuse(torch.cat([t, f, c], dim=1))

        # Residual: cộng thông tin gốc
        return fused + self.residual(x)

# =====================================================================
# MODULE B: LocalRefineBlock
# Depthwise (3×3) + Pointwise (1×1) → tinh chỉnh cục bộ → residual
# =====================================================================
class LocalRefineBlock(nn.Module):
    def __init__(self, ch, dropout=0.0):
        super(LocalRefineBlock, self).__init__()

        # Depthwise: trộn thông tin không gian lân cận
        self.dw_conv = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=3, padding=1, groups=ch, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True)
        )
        # Pointwise: học tương tác giữa các kênh
        self.pw_conv = nn.Sequential(
            nn.Conv2d(ch, ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch),
            nn.ReLU(inplace=True)
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        out = self.dw_conv(x)
        out = self.pw_conv(out)
        out = self.dropout(out)
        return out + x  # Residual

# =====================================================================
# HybridDownsample - Giảm mẫu lai (giữ nguyên từ bản gốc)
# =====================================================================
class HybridDownsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(HybridDownsample, self).__init__()
        self.max_pool = nn.MaxPool2d(2, 2)
        self.learnable_pool = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        self.match_channels = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        p1 = self.match_channels(self.max_pool(x))
        p2 = self.learnable_pool(x)
        return p1 + p2

# =====================================================================
# MÔ HÌNH CHÍNH
# =====================================================================
class MyStudentCNN(nn.Module):
    def __init__(self, label_dim=35, input_tdim=128, input_fdim=128, imagenet_pretrain=False):
        super(MyStudentCNN, self).__init__()

        num_classes = label_dim

        # ── Lớp xen kẽ 1: 1 → 32 ──────────────────────────────────
        # (B, 1, 128, 128) → (B, 32, 64, 64)
        self.tri1  = TriAxialBlock(1, 32)
        self.loc1  = LocalRefineBlock(32, dropout=0.0)
        self.down1 = HybridDownsample(32, 32)

        # ── Lớp xen kẽ 2: 32 → 64 ─────────────────────────────────
        # (B, 32, 64, 64) → (B, 64, 32, 32)
        self.tri2  = TriAxialBlock(32, 64)
        self.loc2  = LocalRefineBlock(64, dropout=0.1)
        self.down2 = HybridDownsample(64, 64)

        # ── Lớp xen kẽ 3: 64 → 128 ────────────────────────────────
        # (B, 64, 32, 32) → (B, 128, 16, 16)
        self.tri3  = TriAxialBlock(64, 128)
        self.loc3  = LocalRefineBlock(128, dropout=0.3)
        self.down3 = HybridDownsample(128, 128)

        # ── Classification Head ────────────────────────────────────
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dense   = nn.Linear(128, num_classes)

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)

        # Lớp xen kẽ 1
        x = self.tri1(x)   # Trích xuất 3 trục
        x = self.loc1(x)   # Tinh chỉnh cục bộ
        x = self.down1(x)

        # Lớp xen kẽ 2
        x = self.tri2(x)
        x = self.loc2(x)
        x = self.down2(x)

        # Lớp xen kẽ 3
        x = self.tri3(x)
        x = self.loc3(x)
        x = self.down3(x)

        # Head
        out = self.adaptive_avg_pool(x)
        out = self.flatten(out)
        out = self.dense(out)
        return out