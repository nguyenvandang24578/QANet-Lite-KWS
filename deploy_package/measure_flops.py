import onnx_tool
import os
import numpy as np
import onnxruntime as ort
import io
import sys

MODELS_DIR = "models_onnx"
models = [
    "custom_cnn_v1_kd.onnx",
    "custom_cnn_v1_scratch.onnx",
    "resnet18.onnx",
    "mobilenetv2.onnx",
    "ast_teacher.onnx"
]

# List to store results for the final summary table
summary_results = []

for m in models:
    path = os.path.join(MODELS_DIR, m)
    if not os.path.exists(path):
        continue
        
    print(f"\n{'='*70}")
    print(f"PROFILING FLOPs/MACs FOR: {m}")
    print(f"{'='*70}")
    
    try:
        # 1. Extract input shape information
        sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        inp = sess.get_inputs()[0]
        inp_name = inp.name
        raw_shape = inp.shape
        
        # 2. Force static shape for Batch Size = 1 (resolve dynamic axes)
        fixed_shape = [1 if (x is None or isinstance(x, str)) else x for x in raw_shape]
        print(f"Forced Input Shape: {fixed_shape}")
        
        dummy_input = np.zeros(fixed_shape, dtype=np.float32)
        
        # 3. STDOUT REDIRECTION TRICK: Capture the output table from onnx_tool
        old_stdout = sys.stdout
        mystdout = io.StringIO()
        try:
            sys.stdout = mystdout
            # Run the profile function (it prints a detailed table to standard output)
            onnx_tool.model_profile(path, dynamic_shapes={inp_name: dummy_input})
        finally:
            # Restore standard output
            sys.stdout = old_stdout
            
        output = mystdout.getvalue()
        
        # Print the captured table to the console for visibility
        print(output)
        
        # 4. Automatically parse the "Total" row to extract numerical metrics
        macs_val = 0
        params_val = 0
        for line in output.split('\n'):
            if line.startswith("Total"):
                tokens = line.split()
                if len(tokens) >= 7:
                    # Convert string format (e.g., "1,023,596,579") to float
                    macs_val = float(tokens[2].replace(',', ''))
                    params_val = float(tokens[6].replace(',', ''))
        
        flops_val = macs_val * 2  # Standard conversion: 1 MAC = 2 FLOPs
        
        # Save parsed metrics to the summary list
        summary_results.append({
            "model": m,
            "macs": macs_val,
            "flops": flops_val,
            "params": params_val
        })
        
    except Exception as e:
        print(f"ERROR DURING PROFILING: {e}")

# ======================================================================
# PRINT FINAL SUMMARY TABLE
# ======================================================================
print("\n" + "="*85)
print("MODEL COMPLEXITY SUMMARY TABLE".center(85))
print("="*85)
print(f"{'MODEL':<30} | {'MACs (Giga)':<12} | {'FLOPs (Giga)':<12} | {'PARAMS (Million)':<15}")
print("-" * 85)

for res in summary_results:
    m = res['model']
    macs_g = res['macs'] / 1e9       # Convert to Giga (10^9)
    flops_g = res['flops'] / 1e9     # Convert to Giga (10^9)
    params_m = res['params'] / 1e6   # Convert to Mega (10^6)
    
    print(f"{m:<30} | {macs_g:>8.2f} G | {flops_g:>8.2f} G | {params_m:>10.2f} M")
    
print("="*85)