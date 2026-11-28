import torch
import inspect
import os
import sys
import onnx

# ==============================================================================
# RESOLVE ABSOLUTE IMPORT PATH ISSUES
# ==============================================================================
# 1. Get the exact directory of the current export_onnx.py script
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. Calculate the path two levels up (../../) and then into the 'src' directory
SRC_DIR = os.path.abspath(os.path.join(CURRENT_DIR, '../../src'))

print(f"{'='*50}")
print(f"[INFO] Detecting 'src' directory at: {SRC_DIR}")
if not os.path.exists(SRC_DIR):
    print("[ERROR] Cannot find 'src' directory at the specified path!")
    sys.exit(1)
else:
    print("[SUCCESS] Successfully located 'src' directory.")
print(f"{'='*50}\n")

# 3. Force Python to prioritize this 'src' directory for module imports
sys.path.insert(0, SRC_DIR)

# ==============================================================================
# IMPORTS SHOULD NOW WORK RELIABLY
# ==============================================================================
try:
    from models.my_cnn import MyStudentCNN
    from models.qanet_v2 import QANetLiteV2
    from models.benchmark_models import ResNet18Audio, MobileNetV2Audio
    from models.ast_models import ASTModel
except ImportError as e:
    print(f"[ERROR] Import failed: {e}")
    sys.exit(1)

# --- STANDARD EXPORT FUNCTION ---
def export_to_onnx(model, checkpoint_path, output_name):
    print(f"Processing: {output_name}")
    try:
        if not os.path.exists(checkpoint_path):
            print(f"   > SKIPPING - Weights file not found: {checkpoint_path}\n")
            return

        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Handle state_dict keys from DataParallel training (remove 'module.' prefix)
        if 'module' in list(checkpoint.keys())[0]:
            checkpoint = {k.replace('module.', ''): v for k, v in checkpoint.items()}
            
        model.load_state_dict(checkpoint)
        model.eval() # CRITICAL: Set model to evaluation mode (disable dropout/batchnorm updates)
        
        # Standard Dummy Input (Batch=1, Frequency=128, Time=128)
        dummy_input = torch.randn(1, 128, 128)
        
        # Exporting to ONNX format
        # torch >= 2.9 defaults to the new dynamo exporter, which emits a newer
        # opset/IR that the onnxruntime / TensorRT on Jetson Nano (JetPack 4.x)
        # cannot load. Force the classic TorchScript exporter when available.
        extra = {}
        if 'dynamo' in inspect.signature(torch.onnx.export).parameters:
            extra['dynamo'] = False
        torch.onnx.export(model, dummy_input, output_name, 
                          export_params=True, # Store the trained weights
                          opset_version=11,   # Ensure compatibility with older TensorRT/ONNX Runtime versions
                          do_constant_folding=True, # Optimize graph by folding constant nodes
                          input_names=['input'], 
                          output_names=['output'],
                          **extra)
        
        # Validation: Verify the integrity of the exported ONNX model
        onnx_model = onnx.load(output_name)
        onnx.checker.check_model(onnx_model)
        print(f"   > ONNX IR version {onnx_model.ir_version}, opset "
              f"{[o.version for o in onnx_model.opset_import if o.domain in ('', 'ai.onnx')]}")
        
        size_mb = os.path.getsize(output_name) / (1024 * 1024)
        print(f"   > SUCCESS! Model Size: {size_mb:.2f} MB\n")
        
    except Exception as e:
        print(f"   [ERROR] DURING CONVERSION:\n{e}\n")

# --- MAIN EXECUTION ---
if __name__ == '__main__':
    os.makedirs('models_onnx', exist_ok=True)
    
    models_to_convert = [
        # QANet-Lite v2 (KD and scratch, seed 0)
        (QANetLiteV2(label_dim=35),
         './exp/v2b-kd-qanet_v2-s0/models/best_audio_model.pth',
         'models_onnx/qanet_v2_kd.onnx'),
        (QANetLiteV2(label_dim=35),
         './exp/v2b-scratch-qanet_v2-s0/models/best_audio_model.pth',
         'models_onnx/qanet_v2_scratch.onnx'),

        # Custom CNN V1 (Knowledge Distillation)
        (MyStudentCNN(label_dim=35), 
         './exp/student-custom-KD-Distillation/models/best_audio_model.pth', 
         'models_onnx/custom_cnn_v1_kd.onnx'),
         
        # Custom CNN V1 (Trained from Scratch - Baseline)
        (MyStudentCNN(label_dim=35), 
         './exp/student-cnn-baseline-lr0.001-b64/models/best_audio_model.pth', 
         'models_onnx/custom_cnn_v1_scratch.onnx'),

        # ResNet18 Benchmark Model
        (ResNet18Audio(label_dim=35, pretrained=False), 
         './exp/benchmark-resnet18-lr0.001-b64/models/best_audio_model.pth', 
         'models_onnx/resnet18.onnx'),

        # MobileNetV2 Benchmark Model
        (MobileNetV2Audio(label_dim=35, pretrained=False), 
         './exp/benchmark-mobilenetv2-lr0.001-b64/models/best_audio_model.pth', 
         'models_onnx/mobilenetv2.onnx'),
         
        # AST Teacher Model
        (ASTModel(label_dim=35, fstride=10, tstride=10, input_fdim=128, input_tdim=128, imagenet_pretrain=False, audioset_pretrain=False), 
         './exp/test-speechcommands-f10-t10-pTrue-b32-lr2.5e-4-decoupe/models/best_audio_model.pth', 
         'models_onnx/ast_teacher.onnx')
    ]

    for model, ckpt, out_name in models_to_convert:
        export_to_onnx(model, ckpt, out_name)
        
    print("[COMPLETED] BATCH EXPORT FINISHED! Files are saved in the 'models_onnx' directory.")