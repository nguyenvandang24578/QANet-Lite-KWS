import torch
import torch.nn as nn
import torchvision.models as models

class ResNet18Audio(nn.Module):
    def __init__(self, label_dim=35, pretrained=True):
        super(ResNet18Audio, self).__init__()
        print(f"--- INIT BENCHMARK: RESNET18 (Pretrain={pretrained}) ---")
        
        # --- FIX VERSION COMPATIBILITY ISSUE ---
        # Logic: Attempt to use the newer torchvision API, fallback to the legacy 'pretrained' kwarg if it fails
        try:
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.model = models.resnet18(weights=weights)
        except Exception:   # <--- Catch general exception for older PyTorch versions
            self.model = models.resnet18(pretrained=pretrained)
        # ---------------------------------------

        # Modify the first convolutional layer (3 channels -> 1 channel for audio spectrogram)
        original_conv1 = self.model.conv1
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        
        # Weight adaptation: Average the weights across the 3 original RGB channels
        if pretrained:
            with torch.no_grad():
                self.model.conv1.weight.data = original_conv1.weight.data.mean(dim=1, keepdim=True)
        
        # Modify the final classification layer
        # ResNet18 outputs 512 features before the fully connected layer
        self.model.fc = nn.Linear(512, label_dim)

    def forward(self, x):
        # Add channel dimension: [Batch, Time, Freq] -> [Batch, 1, Time, Freq]
        if x.ndim == 3:
            x = x.unsqueeze(1)
        return self.model(x)


class MobileNetV2Audio(nn.Module):
    def __init__(self, label_dim=35, pretrained=True):
        super(MobileNetV2Audio, self).__init__()
        print(f"--- INIT BENCHMARK: MOBILENET_V2 (Pretrain={pretrained}) ---")

        # --- FIX VERSION COMPATIBILITY ISSUE ---
        try:
            weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
            self.model = models.mobilenet_v2(weights=weights)
        except Exception:   # <--- Catch general exception for older PyTorch versions
            self.model = models.mobilenet_v2(pretrained=pretrained)
        # ---------------------------------------

        # Modify the first layer
        # MobileNetV2 features[0][0] is the first Conv2d layer
        original_first = self.model.features[0][0]
        self.model.features[0][0] = nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1, bias=False)
        
        # Weight adaptation for 1-channel input
        if pretrained:
            with torch.no_grad():
                self.model.features[0][0].weight.data = original_first.weight.data.mean(dim=1, keepdim=True)

        # Modify the final classification layer
        # MobileNetV2 classifier[1] is the final Linear layer (input size: 1280)
        self.model.classifier[1] = nn.Linear(1280, label_dim)

    def forward(self, x):
        # Add channel dimension: [Batch, Time, Freq] -> [Batch, 1, Time, Freq]
        if x.ndim == 3:
            x = x.unsqueeze(1)
        return self.model(x)