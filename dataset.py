import torch
from torch.utils.data import Dataset
import numpy as np
import pandas as pd

class BirdSpectrogramDataset(Dataset):
    """
    A PyTorch Dataset that loads Mel-spectrograms (as .npy files) and their multi-hot encoded labels.
    """
    def __init__(self, df, num_classes=26, transform=None):
        """
        Args:
            df (pd.DataFrame): DataFrame containing columns 'file_path' and 'labels'
                               'labels' should be a list of integer class IDs, e.g. [0, 3] or []
            num_classes (int): Number of bird species/classes.
            transform (callable, optional): PyTorch transform for data augmentation.
        """
        self.df = df.reset_index(drop=True)
        self.num_classes = num_classes
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        file_path = row['file_path']
        
        # Load the pre-computed spectrogram
        # It's expected to have shape (frequency_bins, time_frames), e.g. (128, 626)
        try:
            spectrogram = np.load(file_path)
        except Exception as e:
            # Fallback to zero-spectrogram in case of file loading errors
            spectrogram = np.zeros((128, 626), dtype=np.float32)
            print(f"Error loading {file_path}, using zero array. Detail: {e}")

        # Add channel dimension: (1, height, width) for 2D Conv
        spectrogram = spectrogram[np.newaxis, :, :]  # Shape: (1, 128, 626)
        
        # Convert to Tensor
        x = torch.tensor(spectrogram, dtype=torch.float32)
        
        if self.transform:
            x = self.transform(x)
            
        # Create multi-hot encoded target vector
        y = torch.zeros(self.num_classes, dtype=torch.float32)
        active_labels = row['labels']
        if isinstance(active_labels, list) or isinstance(active_labels, np.ndarray):
            for label in active_labels:
                if 0 <= label < self.num_classes:
                    y[label] = 1.0
                    
        return x, y

if __name__ == "__main__":
    # Test dataset mapping
    # Setup dummy dataframe
    test_df = pd.DataFrame({
        'file_path': ['dummy1.npy', 'dummy2.npy'],
        'labels': [[1, 5], [0]]
    })
    
    # Create two dummy numpy files to verify loading
    np.save('dummy1.npy', np.random.rand(128, 600))
    np.save('dummy2.npy', np.random.rand(128, 600))
    
    dataset = BirdSpectrogramDataset(test_df, num_classes=10)
    print("Dataset length:", len(dataset))
    
    x, y = dataset[0]
    print("Spectrogram Tensor Shape:", x.shape)
    print("Multi-hot Label Vector:", y)
    
    # Clean up test files
    import os
    os.remove('dummy1.npy')
    os.remove('dummy2.npy')
