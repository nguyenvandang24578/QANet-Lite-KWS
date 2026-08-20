import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# 1. BẢN ĐỘ SỐ 1: CROSS-SPATIAL SAM (Nâng cấp từ SAM gốc của bạn)
# Dùng bộ lọc chữ thập (1x7 và 7x1) thay vì hình vuông (7x7)
# =====================================================================
class CrossSpatialSAM(nn.Module):
    def __init__(self, bias=False):
        super(CrossSpatialSAM, self).__init__()
        self.bias = bias
        # Quét ngang (Thời gian)
        self.conv_h = nn.Conv2d(2, 1, kernel_size=(1, 7), padding=(0, 3), bias=self.bias)
        # Quét dọc (Tần số)
        self.conv_v = nn.Conv2d(2, 1, kernel_size=(7, 1), padding=(3, 0), bias=self.bias)

    def forward(self, x):
        max_val = torch.max(x, 1)[0].unsqueeze(1)
        avg_val = torch.mean(x, 1).unsqueeze(1)
        concat = torch.cat((max_val, avg_val), dim=1)
        
        # Nhìn theo 2 trục độc lập và cộng dồn sự chú ý
        out_h = self.conv_h(concat)
        out_v = self.conv_v(concat)
        
        output = torch.sigmoid(out_h + out_v) * x 
        return output 

class CustomCBAM(nn.Module):
    def __init__(self, channels, r):
        super(CustomCBAM, self).__init__()
        # Giữ nguyên CAM của bạn, chỉ thay SAM thành bản "độ"
        self.cam = CAM(channels, r) 
        self.sam = CrossSpatialSAM(bias=False)

    def forward(self, x):
        output = self.cam(x)
        output = self.sam(output)
        return output + x 

# (Giữ nguyên class CAM của bạn ở đây)
class CAM(nn.Module):
    def __init__(self, channels, r):
        super(CAM, self).__init__()
        self.linear = nn.Sequential(
            nn.Linear(channels, channels // r, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(channels // r, channels, bias=True)
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        max_pool = F.adaptive_max_pool2d(x, 1).view(b, c)
        avg_pool = F.adaptive_avg_pool2d(x, 1).view(b, c)
        
        linear_max = self.linear(max_pool).view(b, c, 1, 1)
        linear_avg = self.linear(avg_pool).view(b, c, 1, 1)
        
        return torch.sigmoid(linear_max + linear_avg) * x 

# =====================================================================
# 2. BẢN ĐỘ SỐ 2: TÍCH CHẬP PHI ĐỐI XỨNG (Để bắt vệt sóng radar)
# =====================================================================
class AsymmetricConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(AsymmetricConvBlock, self).__init__()
        # Nhánh 1: Bắt vệt dài (1x5 rồi 5x1)
        self.branch_long = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=(1, 5), padding=(0, 2)),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=(5, 1), padding=(2, 0)),
            nn.BatchNorm2d(out_ch)
        )
        # Nhánh 2: Bắt chi tiết cục bộ (3x3)
        self.branch_local = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch)
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        long_feat = self.branch_long(x)
        local_feat = self.branch_local(x)
        # Cộng hai góc nhìn lại
        return self.act(long_feat + local_feat)

# =====================================================================
# 3. BẢN ĐỘ SỐ 3: GIẢM MẪU LAI (Hybrid Pooling)
# =====================================================================
class HybridDownsample(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(HybridDownsample, self).__init__()
        self.max_pool = nn.MaxPool2d(2, 2)
        # Convolution sải bước = 2 để học thêm các chi tiết bị MaxPool bỏ sót
        self.learnable_pool = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1)
        
        # Nếu số kênh thay đổi, cần ép kênh của MaxPool cho khớp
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
        
        in_chans = 1 
        num_classes = label_dim

        # Block 1 (Sử dụng Conv Phi đối xứng)
        self.conv1_1 = AsymmetricConvBlock(in_chans, 16)
        self.conv1_2 = AsymmetricConvBlock(16, 16)
        
        self.conv1_3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(32),
            CustomCBAM(32, r=4) # Dùng CBAM "độ"
        )
        self.down1 = HybridDownsample(32, 32) # Giảm mẫu lai
        
        self.skip1 = nn.Sequential(
            nn.Conv2d(in_chans, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32)
        )

        # Block 2
        self.conv2_1 = AsymmetricConvBlock(32, 64)
        self.conv2_2 = AsymmetricConvBlock(32, 64)
        
        self.conv2_3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm2d(64),
            CustomCBAM(64, r=4)
        )
        self.down2 = HybridDownsample(64, 64)
        
        self.skip2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=1),
            nn.BatchNorm2d(64)
        )

        # Block 3 (Giữ thiết kế Depthwise gốc của bạn cho nhẹ)
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1, groups=64, bias=False),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, 1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            CustomCBAM(64, r=4),
            nn.Dropout(0.3)
        )
        self.down3 = HybridDownsample(64, 64)

        # Block 4 (Chuyển sang 128 kênh)
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, groups=64, bias=False),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 128, 1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            CustomCBAM(128, r=4),
            nn.Dropout(0.3)
        )
        self.down4 = HybridDownsample(128, 128)

        # Head đã được tinh gọn (bỏ bớt các lớp Dense 128 dư thừa)
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dense = nn.Sequential(
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        if x.ndim == 3:
            x = x.unsqueeze(1) 
        
        # Block 1
        previous_x1 = x 
        x_out = self.conv1_1(x) 
        x1 = self.conv1_2(x_out) 
        
        # Concat nhánh 16+16 = 32
        x_block1 = torch.cat((x_out, x1), dim=1) 
        x_block1 = self.conv1_3(x_block1) 
        
        res1 = self.skip1(previous_x1)
        x_block1 = x_block1 + res1
        x_block1 = self.down1(x_block1)

        # Block 2
        previous_x2 = x_block1
        x_out2 = self.conv2_1(x_block1) 
        x2 = self.conv2_2(previous_x2) 
        
        x_block2 = x_out2 + x2 
        x_block2 = self.conv2_3(x_block2) 
        
        res2 = self.skip2(previous_x2)
        x_block2 = x_block2 + res2
        x_block2 = self.down2(x_block2)

        # Block 3
        x_block3 = self.conv3(x_block2)
        x_block3 = x_block3 + x_block2 # Skip connection nội bộ
        x_block3 = self.down3(x_block3)

        # Block 4
        x_block4 = self.conv4(x_block3)
        x_block4 = self.down4(x_block4)

        # Output
        out = self.adaptive_avg_pool(x_block4)
        out = self.flatten(out)
        out = self.dense(out)

        return out