import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# CAM - Channel Attention Module (giữ nguyên)
# =====================================================================
class CAM(nn.Module):
    def __init__(self, channels, r):
        super(CAM, self).__init__()
        mid = max(1, channels // r)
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
# Helper: Depthwise Separable Conv (DW + PW)
# Thay thế Conv2d(in, out, 3x3) chuẩn → giảm params ~8x
# =====================================================================
def dw_sep_conv(in_ch, out_ch):
    """Depthwise Separable Conv: DW(3x3) + PW(1x1) + BN + ReLU"""
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1,
                  groups=in_ch, bias=False),        # Depthwise: in_ch * 9 params
        nn.Conv2d(in_ch, out_ch, kernel_size=1,
                  bias=False),                       # Pointwise: in_ch * out_ch params
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True)
    )


# =====================================================================
# MODULE A: QuadAxialBlock (Lite)
# Thay đổi so với v1:
#   - branch_local: full Conv2d(3x3) → DW Separable  [tiết kiệm ~65K]
# Giữ nguyên: branch_time, branch_freq, branch_channel, Dynamic Weighted Fusion
# =====================================================================
class QuadAxialBlock(nn.Module):
    def __init__(self, in_ch, out_ch, r=4):
        super(QuadAxialBlock, self).__init__()

        safe_r = max(1, min(r, in_ch))

        # ── Nhánh 1: Local (DW Sep 3×3) — tiết kiệm ~8x params ──────
        self.branch_local = dw_sep_conv(in_ch, out_ch)

        # ── Nhánh 2: Time axis (1×3) ─────────────────────────────────
        self.branch_time = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(1, 3),
                      padding=(0, 1), bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # ── Nhánh 3: Frequency axis (3×1) ────────────────────────────
        self.branch_freq = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(3, 1),
                      padding=(1, 0), bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # ── Nhánh 4: Channel axis (CAM + projection) ──────────────────
        self.branch_channel = nn.Sequential(
            CAM(in_ch, r=safe_r),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # ── Dynamic Weighted Fusion ───────────────────────────────────
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, 4, bias=True)
        )

        # ── Residual projection ───────────────────────────────────────
        self.residual = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        f_local = self.branch_local(x)
        f_time  = self.branch_time(x)
        f_freq  = self.branch_freq(x)
        f_ch    = self.branch_channel(x)

        w = torch.softmax(self.router(x), dim=1)
        w = w.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (B, 4, 1, 1, 1)

        branches = torch.stack([f_local, f_time, f_freq, f_ch], dim=1)
        fused = (w * branches).sum(dim=1)

        return fused + self.residual(x)


# =====================================================================
# MODULE B: CrossAxisDownsample (Lite)
# Thay đổi so với v1:
#   - self.down: full Conv2d(3x3, stride=2) → DW Sep stride=2 [tiết kiệm ~55K]
# Giữ nguyên: cross-modulation Time ↔ Freq
# =====================================================================
class CrossAxisDownsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(CrossAxisDownsample, self).__init__()

        # ── Bước 1: DW Sep stride=2 ───────────────────────────────────
        # Cũ: Conv2d(in, out, 3, stride=2) = in*out*9 params  (~37K với 64ch)
        # Mới: DW(in*9) + PW(in*out)                          (~5K với 64ch)
        self.down = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=2,
                      padding=1, groups=in_ch, bias=False),   # Depthwise stride=2
            nn.Conv2d(in_ch, out_ch, kernel_size=1,
                      bias=False),                             # Pointwise
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # ── Bước 2: Cross-axis interaction (giữ nguyên) ───────────────
        self.h_conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=(3, 1),
                      padding=(1, 0), groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch)
        )
        self.w_conv = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=(1, 3),
                      padding=(0, 1), groups=out_ch, bias=False),
            nn.BatchNorm2d(out_ch)
        )

        # Cross-modulation: Time ↔ Freq "nói chuyện" nhau
        self.h_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d((None, 1)),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.w_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, None)),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # Residual: max pool + channel projection
        self.residual = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        )

    def forward(self, x):
        d = self.down(x)

        h = self.h_conv(d)
        w = self.w_conv(d)

        h_attn = self.h_gate(w)
        w_attn = self.w_gate(h)

        h_out = h * h_attn
        w_out = w * w_attn

        fused = self.fuse(h_out + w_out)
        return fused + self.residual(x)


# =====================================================================
# QAFNet-Lite: Quad-Axial Fusion Network (< 300K params)
#
# Thay đổi so với v1:
#   1. branch_local dùng DW Separable Conv          → tiết kiệm ~65K
#   2. Channel tối đa: 128 → 96                     → tiết kiệm ~60K
#   3. down trong CrossAxisDownsample dùng DW Sep   → tiết kiệm ~55K
#   4. Head: Linear(96 → 35) trực tiếp              → tiết kiệm ~7K
#
# Tổng tiết kiệm: ~187K  |  Ước tính: ~170–200K params
# =====================================================================

# =====================================================================
# MODULE A_NoCAM: TriAxialBlock (Ablation study: No CAM)
# Lược bỏ branch_channel (CAM), chỉ giữ lại Local, Time, Freq
# =====================================================================
class TriAxialBlock_NoCAM(nn.Module):
    def __init__(self, in_ch, out_ch, r=4):
        super(TriAxialBlock_NoCAM, self).__init__()

        # ── Nhánh 1: Local (DW Sep 3x3) ──────────────────────────────
        self.branch_local = dw_sep_conv(in_ch, out_ch)

        # ── Nhánh 2: Time axis (1x3) ─────────────────────────────────
        self.branch_time = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(1, 3),
                      padding=(0, 1), bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # ── Nhánh 3: Frequency axis (3x1) ────────────────────────────
        self.branch_freq = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(3, 1),
                      padding=(1, 0), bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

        # BỎ branch_channel (CAM) ở đây

        # ── Dynamic Weighted Fusion (Cập nhật output từ 4 -> 3) ──────
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_ch, 3, bias=True) # Chỉ còn 3 nhánh
        )

        # ── Residual projection ──────────────────────────────────────
        self.residual = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        f_local = self.branch_local(x)
        f_time  = self.branch_time(x)
        f_freq  = self.branch_freq(x)

        # Tính toán trọng số cho 3 nhánh
        w = torch.softmax(self.router(x), dim=1)
        w = w.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # (B, 3, 1, 1, 1)

        branches = torch.stack([f_local, f_time, f_freq], dim=1)
        fused = (w * branches).sum(dim=1)

        return fused + self.residual(x)


# =====================================================================
# QAFNet-Lite NoCAM (Ablation Study)
# Thay thế toàn bộ QuadAxialBlock bằng TriAxialBlock_NoCAM
# =====================================================================
class MyStudentCNN_nocam(nn.Module):
    def __init__(self, label_dim=35, input_tdim=128, input_fdim=128,
                 imagenet_pretrain=False):
        super(MyStudentCNN_nocam, self).__init__()

        num_classes = label_dim

        # ── Stage 1: 1 -> 32 ─────────────────────────────────────────
        self.A1 = TriAxialBlock_NoCAM(1,  32)
        self.B1 = CrossAxisDownsample(32, 32)

        # ── Stage 2: 32 -> 64 ────────────────────────────────────────
        self.A2 = TriAxialBlock_NoCAM(32, 64)
        self.B2 = CrossAxisDownsample(64, 64)

        # ── Stage 3: 64 -> 96 ────────────────────────────────────────
        self.A3 = TriAxialBlock_NoCAM(64, 96)
        self.B3 = CrossAxisDownsample(96, 96)
        
        # ── Stage 4: 96 -> 128 ───────────────────────────────────────
        # self.A4 = TriAxialBlock_NoCAM(96, 128)
        # self.B4 = CrossAxisDownsample(128, 128)

        # ── Classification Head ──────────────────────────────────────
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),    # (B, 128, 1, 1)
            nn.Flatten(),               # (B, 128)
            nn.Dropout(0.3),
            nn.Linear(96, num_classes) # (B, 35)
        )

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (B, 1, T, F)

        x = self.A1(x)
        x = self.B1(x)

        x = self.A2(x)
        x = self.B2(x)

        x = self.A3(x)
        x = self.B3(x)        
        
        # x = self.A4(x)
        # x = self.B4(x)

        return self.head(x)

class MyStudentCNN(nn.Module):
    """
    QAFNet-Lite — Quad-Axial Fusion Network (Lightweight)

    Novelty so với SOTA:
    1. QuadAxialBlock: 4 nhánh song song với Dynamic Weighted Fusion
    2. CrossAxisDownsample: cross-modulation Time ↔ Freq
    3. Toàn bộ dùng DW Separable Conv → cân bằng accuracy vs params
    """
    def __init__(self, label_dim=35, input_tdim=128, input_fdim=128,
                 imagenet_pretrain=False):
        super(MyStudentCNN, self).__init__()

        num_classes = label_dim

        # ── Stage 1: 1 → 32 ─────────────────────────────────────────
        # Input: (B, 1, 128, 128)
        self.A1 = QuadAxialBlock(1,  32)
        self.B1 = CrossAxisDownsample(32, 32)
        # Output: (B, 32, 64, 64)

        # ── Stage 2: 32 → 64 ────────────────────────────────────────
        self.A2 = QuadAxialBlock(32, 64)
        self.B2 = CrossAxisDownsample(64, 64)
        # Output: (B, 64, 32, 32)

        # # ── Stage 3: 64 → 96 ─────────────────────────────── [96 thay vì 128]
        self.A3 = QuadAxialBlock(64, 96)
        self.B3 = CrossAxisDownsample(96, 96)
        # Output: (B, 96, 16, 16)
        self.A4 = QuadAxialBlock(96, 128)
        self.B4 = CrossAxisDownsample(128, 128)
        # ── Classification Head (đơn giản hơn) ───────────────────────
        # Bỏ lớp Linear trung gian 128→64, dùng thẳng 96→35
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),    # (B, 96, 1, 1)
            nn.Flatten(),               # (B, 96)
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)  # (B, 35)
        )

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1)  # (B, 1, T, F)

        x = self.A1(x)
        x = self.B1(x)

        x = self.A2(x)
        x = self.B2(x)

        x = self.A3(x)
        x = self.B3(x)        
        
        x = self.A4(x)
        x = self.B4(x)

        return self.head(x)


# =====================================================================
# MODULE A_NoLocal: Ablation — No Local branch
# =====================================================================
class TriAxialBlock_NoLocal(nn.Module):
    def __init__(self, in_ch, out_ch, r=4):
        super(TriAxialBlock_NoLocal, self).__init__()
        safe_r = max(1, min(r, in_ch))

        # Giữ: Time, Freq, Channel — Bỏ: Local
        self.branch_time = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(1, 3),
                      padding=(0, 1), bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )
        self.branch_freq = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(3, 1),
                      padding=(1, 0), bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )
        self.branch_channel = nn.Sequential(
            CAM(in_ch, r=safe_r),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )

        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(in_ch, 3, bias=True)
        )
        self.residual = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        f_time = self.branch_time(x)
        f_freq = self.branch_freq(x)
        f_ch   = self.branch_channel(x)

        w = torch.softmax(self.router(x), dim=1)
        w = w.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        branches = torch.stack([f_time, f_freq, f_ch], dim=1)
        fused = (w * branches).sum(dim=1)
        return fused + self.residual(x)


# =====================================================================
# MODULE A_NoTime: Ablation — No Time branch
# =====================================================================
class TriAxialBlock_NoTime(nn.Module):
    def __init__(self, in_ch, out_ch, r=4):
        super(TriAxialBlock_NoTime, self).__init__()
        safe_r = max(1, min(r, in_ch))

        # Giữ: Local, Freq, Channel — Bỏ: Time
        self.branch_local = dw_sep_conv(in_ch, out_ch)
        self.branch_freq = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(3, 1),
                      padding=(1, 0), bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )
        self.branch_channel = nn.Sequential(
            CAM(in_ch, r=safe_r),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )

        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(in_ch, 3, bias=True)
        )
        self.residual = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        f_local = self.branch_local(x)
        f_freq  = self.branch_freq(x)
        f_ch    = self.branch_channel(x)

        w = torch.softmax(self.router(x), dim=1)
        w = w.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        branches = torch.stack([f_local, f_freq, f_ch], dim=1)
        fused = (w * branches).sum(dim=1)
        return fused + self.residual(x)


# =====================================================================
# MODULE A_NoFreq: Ablation — No Freq branch
# =====================================================================
class TriAxialBlock_NoFreq(nn.Module):
    def __init__(self, in_ch, out_ch, r=4):
        super(TriAxialBlock_NoFreq, self).__init__()
        safe_r = max(1, min(r, in_ch))

        # Giữ: Local, Time, Channel — Bỏ: Freq
        self.branch_local = dw_sep_conv(in_ch, out_ch)
        self.branch_time = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(1, 3),
                      padding=(0, 1), bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )
        self.branch_channel = nn.Sequential(
            CAM(in_ch, r=safe_r),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True)
        )

        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(in_ch, 3, bias=True)
        )
        self.residual = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch)
        ) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        f_local = self.branch_local(x)
        f_time  = self.branch_time(x)
        f_ch    = self.branch_channel(x)

        w = torch.softmax(self.router(x), dim=1)
        w = w.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        branches = torch.stack([f_local, f_time, f_ch], dim=1)
        fused = (w * branches).sum(dim=1)
        return fused + self.residual(x)


# =====================================================================
# Ablation Models: w/o Local, w/o Time, w/o Freq
# Cùng kiến trúc 3 stages như MyStudentCNN, chỉ thay QuadAxialBlock
# =====================================================================
class MyStudentCNN_nolocal(nn.Module):
    """Ablation: Remove Local (DW Sep 3×3) branch"""
    def __init__(self, label_dim=35, input_tdim=128, input_fdim=128,
                 imagenet_pretrain=False):
        super(MyStudentCNN_nolocal, self).__init__()
        self.A1 = TriAxialBlock_NoLocal(1,  32)
        self.B1 = CrossAxisDownsample(32, 32)
        self.A2 = TriAxialBlock_NoLocal(32, 64)
        self.B2 = CrossAxisDownsample(64, 64)
        self.A3 = TriAxialBlock_NoLocal(64, 96)
        self.B3 = CrossAxisDownsample(96, 96)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(96, label_dim)
        )

    def forward(self, x):
        if x.ndim == 3: x = x.unsqueeze(1)
        x = self.B1(self.A1(x))
        x = self.B2(self.A2(x))
        x = self.B3(self.A3(x))
        return self.head(x)


class MyStudentCNN_notime(nn.Module):
    """Ablation: Remove Time axis (1×3) branch"""
    def __init__(self, label_dim=35, input_tdim=128, input_fdim=128,
                 imagenet_pretrain=False):
        super(MyStudentCNN_notime, self).__init__()
        self.A1 = TriAxialBlock_NoTime(1,  32)
        self.B1 = CrossAxisDownsample(32, 32)
        self.A2 = TriAxialBlock_NoTime(32, 64)
        self.B2 = CrossAxisDownsample(64, 64)
        self.A3 = TriAxialBlock_NoTime(64, 96)
        self.B3 = CrossAxisDownsample(96, 96)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(96, label_dim)
        )

    def forward(self, x):
        if x.ndim == 3: x = x.unsqueeze(1)
        x = self.B1(self.A1(x))
        x = self.B2(self.A2(x))
        x = self.B3(self.A3(x))
        return self.head(x)


class MyStudentCNN_nofreq(nn.Module):
    """Ablation: Remove Freq axis (3×1) branch"""
    def __init__(self, label_dim=35, input_tdim=128, input_fdim=128,
                 imagenet_pretrain=False):
        super(MyStudentCNN_nofreq, self).__init__()
        self.A1 = TriAxialBlock_NoFreq(1,  32)
        self.B1 = CrossAxisDownsample(32, 32)
        self.A2 = TriAxialBlock_NoFreq(32, 64)
        self.B2 = CrossAxisDownsample(64, 64)
        self.A3 = TriAxialBlock_NoFreq(64, 96)
        self.B3 = CrossAxisDownsample(96, 96)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Dropout(0.3), nn.Linear(96, label_dim)
        )

    def forward(self, x):
        if x.ndim == 3: x = x.unsqueeze(1)
        x = self.B1(self.A1(x))
        x = self.B2(self.A2(x))
        x = self.B3(self.A3(x))
        return self.head(x)


# =====================================================================
# Quick test + đếm params chi tiết
# =====================================================================
if __name__ == "__main__":
    model = MyStudentCNN(label_dim=35)

    # Đếm params tổng
    total     = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{'='*45}")
    print(f"  Total params    : {total:>10,}")
    print(f"  Trainable params: {trainable:>10,}")
    print(f"{'='*45}")

    # Đếm params theo module
    modules = {
        "A1 (QuadAxial  1→ 32)": model.A1,
        "B1 (CrossDown 32→ 32)": model.B1,
        "A2 (QuadAxial 32→ 64)": model.A2,
        "B2 (CrossDown 64→ 64)": model.B2,
        "A3 (QuadAxial 64→ 96)": model.A3,
        "B3 (CrossDown 96→ 96)": model.B3,
        "Head            96→35": model.head,
    }
    print(f"\n  {'Module':<28} {'Params':>10}")
    print(f"  {'-'*40}")
    for name, mod in modules.items():
        n = sum(p.numel() for p in mod.parameters())
        print(f"  {name:<28} {n:>10,}")
    print(f"{'='*45}\n")

    # Test forward pass
    x = torch.randn(2, 128, 128)       # (B, T, F) — input 3D
    out = model(x)
    print(f"  Input  shape: {x.shape}")
    print(f"  Output shape: {out.shape}")   # Expect (2, 35)

