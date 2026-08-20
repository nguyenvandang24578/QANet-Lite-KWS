import numpy as np
import torch
import os
import sys
from tqdm import tqdm

# --- 1. SETUP IMPORT PATHS ---
# Assuming this file is located in 'deploy_package' which is at the same level as 'src' and 'egs'
current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path) # .../deploy_package
root_dir = os.path.dirname(current_dir)          # .../ast-master (Root directory)
sys.path.append(root_dir)
# --------------------------------

from src import dataloader

# --- 2. SETUP DATA PATHS ---
# Path structure: root -> egs -> speechcommands -> data -> ...
DATA_JSON = os.path.join(root_dir, 'egs', 'speechcommands', 'data', 'datafiles', 'speechcommand_eval_data.json')
LABEL_CSV = os.path.join(root_dir, 'egs', 'speechcommands', 'data', 'speechcommands_class_labels_indices.csv')

# Print paths for debugging
print(f"JSON Path: {DATA_JSON}")
print(f"CSV Path:  {LABEL_CSV}")

# Check if JSON file exists
if not os.path.exists(DATA_JSON):
    print("Error: JSON file not found! Please check the path.")
    # Manual fallback if Python cannot resolve relative paths
    # You can hardcode the absolute path here if the error persists
    sys.exit(1)

# --- CONFIGURATION & PROCESSING ---
val_audio_conf = {
    'num_mel_bins': 128, 'target_length': 128, 'freqm': 0, 'timem': 0, 
    'mixup': 0, 'dataset': 'speechcommands', 'mode': 'evaluation', 
    'mean': -6.846, 'std': 5.565, 'noise': False
}

print("Loading Dataloader on the host machine...")
try:
    ds = dataloader.AudiosetDataset(DATA_JSON, label_csv=LABEL_CSV, audio_conf=val_audio_conf)
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False, num_workers=4)
except Exception as e:
    print(f"Error initializing Dataloader: {e}")
    sys.exit(1)

print(f"Total samples: {len(ds)}")

all_inputs = []
all_targets = []

print("Processing and packaging data...")
for audio, label in tqdm(loader):
    np_audio = audio.numpy().astype(np.float32)
    
    # Squeeze dimensions to (128, 128)
    if np_audio.ndim == 4: 
        np_audio = np_audio.squeeze() 
    elif np_audio.ndim == 3:
        np_audio = np.squeeze(np_audio)

    # Extract label
    if label.ndim > 1: 
        target = np.argmax(label.numpy(), axis=1)[0]
    else: 
        target = label.numpy()[0]

    all_inputs.append(np_audio)
    all_targets.append(target)

final_inputs = np.array(all_inputs)
final_targets = np.array(all_targets)

print(f"Input Shape: {final_inputs.shape}")
print(f"Target Shape: {final_targets.shape}")

# Save output files in the current working directory
np.save("test_inputs_clean.npy", final_inputs)
np.save("test_targets_clean.npy", final_targets)

print("\nDONE! Copy these two .npy files to the Jetson Nano for deployment.")