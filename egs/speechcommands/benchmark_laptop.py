import os
import sys
import time
import torch
import numpy as np
import onnxruntime as ort
from tqdm import tqdm

# Setup path to import custom dataloader
basepath = os.path.dirname(os.path.dirname(sys.path[0]))
sys.path.append(basepath)
from src import dataloader

def benchmark_onnx_with_dataloader(model_path, eval_loader):
    print(f"\n{'='*70}")
    print(f"BENCHMARKING MODEL: {os.path.basename(model_path)}")
    print(f"{'='*70}")
    
    try:
        # Prioritize GPU execution (e.g., RTX 4050), fallback to CPU
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session = ort.InferenceSession(model_path, providers=providers)
        active = session.get_providers()
        print(f"Active execution providers: {active}")
        if 'CUDAExecutionProvider' not in active and os.environ.get('ALLOW_CPU', '0') != '1':
            print("   [ERROR] CUDAExecutionProvider is NOT active -> this would be a CPU measurement.")
            print("           Fix CUDA/cuDNN for onnxruntime-gpu (or set ALLOW_CPU=1 to measure on CPU on purpose).")
            return
        input_name = session.get_inputs()[0].name
        
        # --- GPU WARM-UP ---
        # Perform a dummy run to initialize CUDA libraries and avoid measuring startup overhead
        print("Warming up GPU...")
        dummy_input = np.zeros((1, 128, 128), dtype=np.float32)
        session.run(None, {input_name: dummy_input})
        
        correct_preds = 0
        total_samples = 0
        total_inference_time = 0.0
        
        pbar = tqdm(eval_loader, desc="Evaluation Progress", unit="batch")
        
        for audio_input, labels in pbar:
            # Convert PyTorch tensor to Numpy array
            np_input = audio_input.numpy().astype(np.float32)
            
            # === [CRITICAL] FIX INVALID RANK ERROR ===
            # Squeeze channel dimension if data is 4D (B, 1, H, W) -> (B, H, W)
            if np_input.ndim == 4:
                np_input = np_input.squeeze(axis=1)
            # =========================================
            
            # Process labels (handle one-hot encoding if present)
            if labels.ndim > 1:
                target_idx = torch.argmax(labels.long(), axis=1).numpy()
            else:
                target_idx = labels.long().numpy()
            
            batch_size = np_input.shape[0]
            total_samples += batch_size

            # --- MEASURE INFERENCE TIME ---
            # Using perf_counter for high-precision timing
            start_time = time.perf_counter()
            outputs = session.run(None, {input_name: np_input})[0]
            end_time = time.perf_counter()
            
            total_inference_time += (end_time - start_time)

            # --- CALCULATE ACCURACY ---
            preds = np.argmax(outputs, axis=1)
            correct_preds += np.sum(preds == target_idx)
            
        # --- AGGREGATE METRICS ---
        accuracy = (correct_preds / total_samples) * 100.0
        
        # Average latency per sample in milliseconds
        avg_single_latency_ms = (total_inference_time / total_samples) * 1000
        
        # Frames Per Second (FPS)
        fps = total_samples / total_inference_time

        print(f"   > ACCURACY : {accuracy:.4f} %")
        print(f"   > LATENCY  : {avg_single_latency_ms:.3f} ms / sample")
        print(f"   > SPEED    : {fps:.2f} FPS")

    except Exception as e:
        print(f"   [ERROR] DURING BENCHMARK: {e}")
        import traceback
        traceback.print_exc() # Print stack trace for debugging

if __name__ == "__main__":
    # --- CONFIGURATION ---
    data_eval_path = './data/datafiles/speechcommand_eval_data.json' 
    label_csv_path = './data/speechcommands_class_labels_indices.csv'
    
    eval_batch_size = 1 
    num_workers = 4
    
    val_audio_conf = {
        'num_mel_bins': 128, 
        'target_length': 128, 
        'freqm': 0, 'timem': 0, 'mixup': 0, 
        'dataset': 'speechcommands', 
        'mode': 'evaluation', 
        'mean': -6.845978, 
        'std': 5.5654526, 
        'noise': False
    }
    
    print("Loading test DataLoader (speechcommand_eval_data.json)...")
    try:
        eval_dataset = dataloader.AudiosetDataset(data_eval_path, label_csv=label_csv_path, audio_conf=val_audio_conf)
        eval_loader = torch.utils.data.DataLoader(
            eval_dataset, batch_size=eval_batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
        )
        print("DataLoader successfully initialized!")
    except Exception as e:
        print(f"[ERROR] INITIALIZING DATALOADER: {e}")
        sys.exit(1)

    # --- RUN BENCHMARK ---
    model_dir = "models_onnx"
    models_to_test = [
        "qanet_v2_kd.onnx",
        "qanet_v2_scratch.onnx",
        "custom_cnn_cross_kd.onnx",
        "custom_cnn_v1_kd.onnx",
        "custom_cnn_v1_scratch.onnx",
        "resnet18.onnx",
        "mobilenetv2.onnx",
        "ast_teacher.onnx"
    ]
    
    print("\nSTARTING GPU BENCHMARK (FPS & ACCURACY)...")
    for model_file in models_to_test:
        full_path = os.path.join(model_dir, model_file)
        if os.path.exists(full_path):
            benchmark_onnx_with_dataloader(full_path, eval_loader)
        else:
            print(f"[WARNING] Model file not found: {full_path}")