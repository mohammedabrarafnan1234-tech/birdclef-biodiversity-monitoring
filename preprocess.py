#!/usr/bin/env python3
import os
import sys
# pyrefly: ignore [missing-import]
import numpy as np
# pyrefly: ignore [missing-import]
import librosa
# pyrefly: ignore [missing-import]
import librosa.display
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt

def compute_mel_spectrogram(audio_path, sr=32000, n_fft=2048, hop_length=512, n_mels=128, fmin=50, fmax=16000, duration=10.0):
    """
    Loads an audio file, resamples, truncates/pads it to a fixed duration, and computes Log-Mel Spectrogram.
    """
    try:
        # Load audio (mono)
        y, orig_sr = librosa.load(audio_path, sr=sr, mono=True)
    except Exception as e:
        print(f"Error loading {audio_path}: {e}")
        return None

    # Truncate or pad to exactly 'duration' seconds
    target_length = int(sr * duration)
    if len(y) > target_length:
        y = y[:target_length]
    else:
        y = np.pad(y, (0, target_length - len(y)), mode='constant')

    # Compute Mel-spectrogram
    melspec = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, 
        n_mels=n_mels, fmin=fmin, fmax=fmax
    )
    
    # Convert power to dB (log scale)
    melspec_db = librosa.power_to_db(melspec, ref=np.max)
    
    # Min-max normalization to [0, 1] range for stability during training
    min_val = melspec_db.min()
    max_val = melspec_db.max()
    if max_val - min_val > 1e-5:
        melspec_norm = (melspec_db - min_val) / (max_val - min_val)
    else:
        melspec_norm = np.zeros_like(melspec_db)

    return melspec_norm

def save_spectrogram_visualization(melspec, output_path, title="Mel Spectrogram"):
    """
    Saves a plot of the Mel spectrogram as an image file.
    """
    plt.figure(figsize=(10, 4))
    librosa.display.specshow(melspec, sr=32000, hop_length=512, x_axis='time', y_axis='mel')
    plt.colorbar(format='%+2.0f dB')
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def main():
    if len(sys.argv) < 3:
        print("Usage: python preprocess.py <input_audio_path> <output_npy_path> [visualize_png_path]")
        sys.exit(1)
        
    input_path = sys.argv[1]
    output_npy_path = sys.argv[2]
    visualize_png_path = sys.argv[3] if len(sys.argv) > 3 else None
    
    print(f"Processing audio: {input_path}...")
    melspec = compute_mel_spectrogram(input_path)
    
    if melspec is not None:
        # Save as .npy
        os.makedirs(os.path.dirname(output_npy_path) or '.', exist_ok=True)
        np.save(output_npy_path, melspec)
        print(f"Saved spectrogram array to: {output_npy_path} (Shape: {melspec.shape})")
        
        # Optionally save visual output
        if visualize_png_path:
            save_spectrogram_visualization(melspec, visualize_png_path)
            print(f"Saved visual spectrogram plot to: {visualize_png_path}")
    else:
        print("Preprocessing failed.")
        sys.exit(1)

if __name__ == "__main__":
    main()
