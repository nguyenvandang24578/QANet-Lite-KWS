import numpy as np
import onnxruntime as ort
import time
import os
import subprocess
import threading
import re
from tqdm import tqdm

# ==========================================
# CONFIGURATION
# ==========================================
MODELS_DIR = "models_onnx"
MODELS_TO_TEST = [
    "qanet_v2_kd.onnx",
    "qanet_v2_scratch.onnx",
    "custom_cnn_v1_kd.onnx", 
    "custom_cnn_v1_scratch.onnx",
    "resnet18.onnx",
    "mobilenetv2.onnx",
    "ast_teacher.onnx"
]
INPUT_FILE = "test_inputs_clean.npy"
TARGET_FILE = "test_targets_clean.npy"

# Global variables for power monitoring
current_power_w = 0.0
stop_monitor = False

def monitor_tegra_stats():
    """
    Background thread to monitor power consumption continuously using tegrastats.
    Extracts POM_5V_IN or VDD_IN depending on the Jetson board version.
    """
    global current_power_w, stop_monitor
    cmd = ['sudo', 'tegrastats', '--interval', '500']
    try:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        regex = re.compile(r"(POM_5V_IN|VDD_IN)\s+(\d+)/")
        while not stop_monitor:
            line = process.stdout.readline()
            if line:
                match = regex.search(line)
                if match: 
                    # Convert milliWatts to Watts
                    current_power_w = int(match.group(2)) / 1000.0
            time.sleep(0.5)
        process.terminate()
    except Exception as e:
        pass # Silently fail if tegrastats is not available (e.g., not on Jetson)

def benchmark(model_path, inputs, targets):
    filename = os.path.basename(model_path)
    print(f"\n{'='*60}")
    print(f" BENCHMARKING MODEL: {filename}")
    
    try:
        # --- 1. INITIALIZE ONNX SESSION ---
        sess = ort.InferenceSession(model_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
        input_name = sess.get_inputs()[0].name
        
        # Dynamically check expected input shape (3D or 4D)
        expected_shape = sess.get_inputs()[0].shape 
        
        # --- 2. GPU WARM-UP ---
        # Perform dummy inferences to avoid measuring CUDA initialization overhead
        print(" Warming up GPU...")
        dummy = np.zeros((1, 128, 128), dtype=np.float32)
        if len(expected_shape) == 4: 
            dummy = np.expand_dims(dummy, axis=1) # (1, 1, 128, 128)
        for _ in range(10): 
            sess.run(None, {input_name: dummy})

        # --- 3. INFERENCE LOOP ---
        correct = 0
        total_time = 0.0
        power_logs = []
        total_samples = len(inputs)
        
        # Iterate through the pre-processed Numpy array (Minimizes I/O overhead)
        pbar = tqdm(range(total_samples), desc="Testing", unit="sample")
        
        for i in pbar:
            # Fetch sample
            img = inputs[i] # Shape: (128, 128)
            label = targets[i]
            
            # Adjust shape to match specific model requirements
            img_batch = np.expand_dims(img, axis=0) # Add batch dimension -> (1, 128, 128)
            
            # Add channel dimension if model expects 4D input
            if len(expected_shape) == 4:
                img_batch = np.expand_dims(img_batch, axis=1) # -> (1, 1, 128, 128)

            # Log current power consumption synchronously with inference
            if current_power_w > 0: 
                power_logs.append(current_power_w)
            
            # Measure pure inference time (excluding data loading/preprocessing)
            start = time.perf_counter()
            out = sess.run(None, {input_name: img_batch})[0]
            end = time.perf_counter()
            
            total_time += (end - start)
            
            # Evaluate prediction
            pred = np.argmax(out, axis=1)[0]
            if pred == label: 
                correct += 1

        # --- 4. AGGREGATE METRICS ---
        acc = (correct / total_samples) * 100.0
        avg_latency = (total_time / total_samples) * 1000 # ms
        fps = total_samples / total_time
        avg_power = np.mean(power_logs) if power_logs else 0.0
        eff = fps / avg_power if avg_power > 0 else 0.0 # FPS per Watt
        
        print(f"{'-'*40}")
        print(f" Accuracy:   {acc:.4f} %  (Real Test Set)")
        print(f" Latency:    {avg_latency:.2f} ms")
        print(f" Speed:      {fps:.2f} FPS")
        print(f" Power:      {avg_power:.2f} W")
        print(f" Efficiency: {eff:.2f} FPS/W")
        print(f"{'='*60}")

    except Exception as e:
        print(f" Error during benchmarking: {e}")

if __name__ == "__main__":
    # Load pre-processed NPY files to bypass PyTorch DataLoader overhead
    print("⏳ Loading pre-processed data (.npy)...")
    if not os.path.exists(INPUT_FILE):
        print(f" Error: {INPUT_FILE} not found! Please generate it from the host machine first.")
        sys.exit(1)
        
    inputs = np.load(INPUT_FILE)   # Expected shape: (11005, 128, 128)
    targets = np.load(TARGET_FILE) # Expected shape: (11005,)
    print(f" Successfully loaded {len(inputs)} samples.")

    # Initialize and start power monitoring background thread
    t = threading.Thread(target=monitor_tegra_stats, daemon=True)
    t.start()
    
    # Allow tegrastats to stabilize before starting the heavy load
    time.sleep(2)
    
    # Execute benchmarks for all specified models
    for m in MODELS_TO_TEST:
        path = os.path.join(MODELS_DIR, m)
        if os.path.exists(path): 
            benchmark(path, inputs, targets)
        else: 
            print(f" Warning: Missing model file -> {path}")
            
    # Terminate power monitoring thread gracefully
    stop_monitor = True
    t.join()