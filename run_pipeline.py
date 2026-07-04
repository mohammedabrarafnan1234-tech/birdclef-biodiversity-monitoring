#!/usr/bin/env python3
import os
import shutil
import json
# pyrefly: ignore [missing-import]
import numpy as np
import pandas as pd
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
from train import train_model
from model import BirdSoundCNN, SimpleBaselineCNN
from preprocess import compute_mel_spectrogram

def create_synthetic_dataset(data_dir, num_samples=16, num_classes=26):
    """
    Creates a set of mock Mel-spectrogram files (.npy) and a training metadata DataFrame.
    """
    print("\n--- Generating Mock/Synthetic Dataset for Verification ---")
    os.makedirs(os.path.join(data_dir, "spectrograms"), exist_ok=True)
    
    file_paths = []
    labels_list = []
    
    for i in range(num_samples):
        spec = np.random.rand(128, 626).astype(np.float32)
        if i % 2 == 0:
            spec[40:50, 100:300] += 0.5
            labels = [1, 5]
        else:
            spec[80:90, 200:400] += 0.5
            labels = [3]
            
        file_path = os.path.join(data_dir, "spectrograms", f"sample_{i}.npy")
        np.save(file_path, spec)
        
        file_paths.append(file_path)
        labels_list.append(labels)
        
    df = pd.DataFrame({
        'file_path': file_paths,
        'labels': labels_list
    })
    
    print(f"Generated {num_samples} mock spectrogram files in: {os.path.join(data_dir, 'spectrograms')}")
    return df

def create_real_preprocessed_dataset(real_dataset_path, data_dir, num_samples=32):
    """
    Reads train.csv, maps classes to integers, processes a subset of audio files to Mel-spectrograms (.npy),
    and returns training/validation DataFrames.
    If train.csv is missing, scans train_audio/ recursively to auto-generate it.
    """
    print("\n--- Preprocessing Real BirdCLEF Audio Dataset Subset ---")
    train_csv = os.path.join(real_dataset_path, "train.csv")
    train_audio_dir = os.path.join(real_dataset_path, "train_audio")
    
    if not os.path.exists(train_csv):
        print(f"train.csv not found. Scanning '{train_audio_dir}' to auto-generate dataset...")
        if not os.path.exists(train_audio_dir):
            raise FileNotFoundError(f"Neither train.csv nor train_audio/ directory found in {real_dataset_path}")
            
        # Scan files
        records = []
        for root, _, files in os.walk(train_audio_dir):
            for file in files:
                if file.lower().endswith(('.wav', '.ogg', '.mp3')):
                    abs_path = os.path.join(root, file)
                    rel_path = os.path.relpath(abs_path, train_audio_dir)
                    
                    # Determine label
                    parts = rel_path.split(os.sep)
                    if len(parts) > 1:
                        # Folder name is the label
                        label = parts[0]
                    else:
                        # Filename prefix before first underscore
                        if "_" in file:
                            label = file.split("_")[0]
                        else:
                            label = "noise"
                            
                    records.append({'filename': rel_path, 'primary_label': label})
                    
        if len(records) == 0:
            raise FileNotFoundError(f"No audio files (.wav, .ogg, .mp3) found in {train_audio_dir}")
            
        df_meta = pd.DataFrame(records)
        df_meta.to_csv(train_csv, index=False)
        print(f"Auto-generated train.csv with {len(df_meta)} files.")
    else:
        df_meta = pd.read_csv(train_csv)
    
    unique_labels = sorted(df_meta['primary_label'].unique())
    num_classes = len(unique_labels)
    label_to_idx = {str(lbl): idx for idx, lbl in enumerate(unique_labels)}
    
    mapping_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(mapping_dir, "data"), exist_ok=True)
    with open(os.path.join(mapping_dir, "data", "class_mapping.json"), "w") as f:
        json.dump(label_to_idx, f, indent=4)
    print(f"Saved class mapping for {num_classes} classes to data/class_mapping.json")
    
    # Avoid sampling more than available records
    n_samples = min(num_samples, len(df_meta))
    sampled_df = df_meta.sample(n=n_samples, random_state=42).reset_index(drop=True)
    
    os.makedirs(os.path.join(data_dir, "spectrograms"), exist_ok=True)
    
    file_paths = []
    labels_list = []
    
    for idx, row in sampled_df.iterrows():
        audio_filename = row['filename']
        audio_path = os.path.join(real_dataset_path, "train_audio", audio_filename)
        
        output_npy_path = os.path.join(data_dir, "spectrograms", f"real_sample_{idx}.npy")
        melspec = compute_mel_spectrogram(audio_path)
        
        if melspec is not None:
            np.save(output_npy_path, melspec)
            file_paths.append(output_npy_path)
            mapped_lbl = label_to_idx[str(row['primary_label'])]
            labels_list.append([mapped_lbl])
            
    df_out = pd.DataFrame({
        'file_path': file_paths,
        'labels': labels_list
    })
    
    print(f"Successfully preprocessed {len(df_out)} real audio files.")
    return df_out, num_classes


def plot_training_results(baseline_hist, proposed_hist, save_path):
    """
    Generates and saves a side-by-side comparison of Loss and Metrics (F1-score & Accuracy).
    """
    epochs = range(1, len(baseline_hist['train_loss']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # 1. Loss Panel
    ax1.plot(epochs, baseline_hist['train_loss'], 'r--', marker='o', label='Baseline Train Loss')
    ax1.plot(epochs, baseline_hist['val_loss'], 'r-', marker='s', label='Baseline Val Loss')
    ax1.plot(epochs, proposed_hist['train_loss'], 'g--', marker='o', label='Proposed Train Loss')
    ax1.plot(epochs, proposed_hist['val_loss'], 'g-', marker='s', label='Proposed Val Loss')
    ax1.set_title('Training & Validation Loss')
    ax1.set_xlabel('Epochs')
    ax1.set_ylabel('Loss (BCE)')
    ax1.legend()
    ax1.grid(True)
    
    # 2. F1 & Accuracy Panel
    ax2.plot(epochs, baseline_hist['val_f1'], 'r--', marker='x', label='Baseline Val F1-Score')
    ax2.plot(epochs, baseline_hist['val_acc'], 'r-', marker='*', label='Baseline Val Accuracy')
    ax2.plot(epochs, proposed_hist['val_f1'], 'g--', marker='x', label='Proposed Val F1-Score')
    ax2.plot(epochs, proposed_hist['val_acc'], 'g-', marker='*', label='Proposed Val Accuracy')
    ax2.set_title('Validation F1-Score & Accuracy')
    ax2.set_xlabel('Epochs')
    ax2.set_ylabel('Score')
    ax2.legend()
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
    print(f"\n[Visual output] Generated loss/metrics comparison plot: {save_path}")

def run_inference(model_path, sample_npy_path, num_classes=26):
    """
    Demonstrates loading a trained checkpoint and making multi-label predictions on a single sample.
    """
    print("\n--- Running Inference Demo ---")
    
    model = BirdSoundCNN(num_classes=num_classes)
    
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    
    spec = np.load(sample_npy_path)
    spec_tensor = torch.tensor(spec, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
    
    with torch.no_grad():
        clip_logits, _ = model(spec_tensor)
        probabilities = torch.sigmoid(clip_logits)[0]
        
    print(f"Predictions for {os.path.basename(sample_npy_path)}:")
    detected = False
    for idx, prob in enumerate(probabilities):
        if prob > 0.5:
            print(f"  Mapped Class Index {idx}: Probability {prob:.2f}")
            detected = True
    if not detected:
        top_probs, top_idx = torch.topk(probabilities, min(5, num_classes))
        print("  No classes exceeded 0.5 threshold. Top 5 guesses:")
        for idx, prob in zip(top_idx, top_probs):
            print(f"    Class {idx.item()}: Prob {prob.item():.2f}")

def main():
    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(project_dir, "temp_test_data")
    os.makedirs(data_dir, exist_ok=True)
    
    dataset_path_file = os.path.join(project_dir, "data", "dataset_path.txt")
    use_real_data = False
    real_dataset_path = None
    
    if os.path.exists(dataset_path_file):
        with open(dataset_path_file, "r") as f:
            real_dataset_path = f.read().strip()
        if os.path.exists(real_dataset_path) and len(os.listdir(real_dataset_path)) > 0:
            use_real_data = True
            
    if use_real_data:
        print(f"Found real dataset downloaded at: {real_dataset_path}")
        try:
            df, num_classes = create_real_preprocessed_dataset(real_dataset_path, data_dir, num_samples=32)
        except Exception as e:
            print(f"Error loading real dataset: {e}. Falling back to synthetic dataset.")
            use_real_data = False
            
    if not use_real_data:
        print("Real BirdCLEF dataset not found or failed to load. Running with generated synthetic dataset.")
        df = create_synthetic_dataset(data_dir)
        num_classes = 26

    if len(df) == 1:
        train_df = df.copy()
        val_df = df.copy()
    elif len(df) == 0:
        print("No samples available. Falling back to synthetic dataset.")
        df = create_synthetic_dataset(data_dir)
        num_classes = 26
        train_size = int(0.75 * len(df))
        train_df = df.iloc[:train_size]
        val_df = df.iloc[train_size:]
    else:
        train_size = int(0.75 * len(df))
        if train_size == 0:
            train_size = 1
        train_df = df.iloc[:train_size]
        val_df = df.iloc[train_size:]

    print(f"Train samples: {len(train_df)} | Validation samples: {len(val_df)}")
    
    # 1. Train Baseline Model (SimpleBaselineCNN)
    print("\n--- Training Baseline Model (SimpleBaselineCNN) ---")
    baseline_model = SimpleBaselineCNN(num_classes=num_classes)
    _, baseline_history = train_model(
        train_df=train_df,
        val_df=val_df,
        num_classes=num_classes,
        epochs=3,
        batch_size=4,
        lr=0.001,
        pooling_type='max',
        model_save_path=os.path.join(project_dir, "models", "baseline_model.pth"),
        model_instance=baseline_model
    )
    
    # 2. Train Main Model (BirdSoundCNN)
    print("\n--- Training Main Model (BirdSoundCNN) ---")
    main_model = BirdSoundCNN(num_classes=num_classes)
    model_save_path = os.path.join(project_dir, "models", "verified_model.pth")
    _, proposed_history = train_model(
        train_df=train_df,
        val_df=val_df,
        num_classes=num_classes,
        epochs=3,
        batch_size=4,
        lr=0.001,
        pooling_type='max',
        model_save_path=model_save_path,
        model_instance=main_model
    )
    
    # 3. Generate Comparative Visualization Plot
    plot_path = os.path.join(project_dir, "models", "loss_metrics_comparison.png")
    plot_training_results(baseline_history, proposed_history, plot_path)
    
    # 4. Display Final Evaluation Metrics Comparison
    print("\n================ EVALUATION METRICS SUMMARY ================")
    print("Model            | Loss    | Accuracy | Precision | Recall  | F1-Score")
    print("----------------------------------------------------------------------")
    print(f"Baseline CNN     | {baseline_history['val_loss'][-1]:.4f}  | {baseline_history['val_acc'][-1]*100:5.2f}% | {baseline_history['val_precision'][-1]*100:7.2f}% | {baseline_history['val_recall'][-1]*100:5.2f}% | {baseline_history['val_f1'][-1]*100:6.2f}%")
    print(f"Proposed CNN     | {proposed_history['val_loss'][-1]:.4f}  | {proposed_history['val_acc'][-1]*100:5.2f}% | {proposed_history['val_precision'][-1]*100:7.2f}% | {proposed_history['val_recall'][-1]*100:5.2f}% | {proposed_history['val_f1'][-1]*100:6.2f}%")
    print("==============================================================")
    
    if len(val_df) > 0:
        sample_to_test = val_df.iloc[0]['file_path']
        run_inference(model_save_path, sample_to_test, num_classes=num_classes)
        
    try:
        shutil.rmtree(data_dir)
        print("\nCleaned up temporary validation dataset files successfully.")
    except Exception as e:
        print(f"Warning: Failed to clean up temp test folder: {e}")

if __name__ == "__main__":
    main()
