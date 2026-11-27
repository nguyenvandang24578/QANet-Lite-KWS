# measure_all.py
import torch
from thop import profile
import sys

# Add 'src' directory to the system path to enable custom module imports
sys.path.append('./src') 

from models.my_cnn import MyStudentCNN
from models.benchmark_models import ResNet18Audio, MobileNetV2Audio
from models.qanet_v2 import QANetLiteV2

def measure(model, name):
    device = torch.device('cpu')
    model = model.to(device)
    model.eval() # Set model to evaluation mode for accurate profiling
    
    # Define standard input size for the audio spectrogram: (Batch, Channel, Time, Freq)
    input_size = (1, 1, 128, 128)
    dummy_input = torch.randn(*input_size).to(device)
    
    # Profile MACs (Multiply-Accumulates) and Parameters using THOP
    macs, params = profile(model, inputs=(dummy_input, ), verbose=False)
    
    # Convert MACs to FLOPs (1 MAC = 2 FLOPs) and format to Giga (10^9)
    flops_g = (macs * 2) / 1e9
    
    # Format parameters to Mega (10^6)
    params_m = params / 1e6
    
    print(f"| {name:<20} | {params_m:<10.3f} M | {flops_g:<10.4f} G |")

print("="*55)
print(f"| {'Model Name':<20} | {'Params':<14} | {'FLOPs':<14} |")
print("="*55)

# 1. Custom Lightweight Model (Ensure configuration matches the training setup)
my_model = MyStudentCNN(label_dim=35)
measure(my_model, "QANet-Lite v1")
measure(QANetLiteV2(label_dim=35), "QANet-Lite v2")

# 2. ResNet-18 Benchmark Baseline
r18 = ResNet18Audio(label_dim=35, pretrained=False)
measure(r18, "ResNet-18")

# 3. MobileNetV2 Benchmark Baseline
mnet = MobileNetV2Audio(label_dim=35, pretrained=False)
measure(mnet, "MobileNetV2")

print("="*55)