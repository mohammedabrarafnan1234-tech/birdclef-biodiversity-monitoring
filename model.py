# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
# pyrefly: ignore [missing-import]
import torch.nn.functional as F

class BirdSoundCNN(nn.Module):
    """
    A 2D CNN architecture for weakly supervised audio tagging.
    Input shape: (batch_size, 1, frequency_bins, time_frames) e.g. (B, 1, 128, 626)
    Output shape: (batch_size, num_classes) representing multi-label predictions
    """
    def __init__(self, num_classes=26, pooling_type='max'):
        super(BirdSoundCNN, self).__init__()
        
        self.num_classes = num_classes
        self.pooling_type = pooling_type
        
        # Convolutional Backbone
        # We use standard 2D convolutions to extract patterns in the 2D spectrogram space.
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 16 x 64 x (time/2)
        )
        
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 32 x 32 x (time/4)
        )
        
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)  # Output: 64 x 16 x (time/8)
        )
        
        self.conv4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, None))  # Collapse frequency dimension. Output: 128 x 1 x (time/8)
        )
        
        # Frame-level classifier (1x1 convolution)
        # Maps feature channels directly to class logits for each temporal frame.
        self.frame_classifier = nn.Conv1d(128, num_classes, kernel_size=1)
        
    def forward(self, x):
        # x is (B, 1, H, W)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)  # (B, 128, 1, W_time_reduced)
        
        # Squeeze the frequency axis (which has size 1 now)
        x = x.squeeze(2)  # (B, 128, W_time_reduced)
        
        # Obtain frame-level predictions/logits
        frame_logits = self.frame_classifier(x)  # (B, num_classes, W_time_reduced)
        
        # Weak supervision aggregation (MIL Pooling)
        # We aggregate predictions along the temporal dimension to make clip-level decisions.
        if self.pooling_type == 'max':
            clip_logits, _ = torch.max(frame_logits, dim=2)  # GMP
        elif self.pooling_type == 'average':
            clip_logits = torch.mean(frame_logits, dim=2)  # GAP
        elif self.pooling_type == 'lse':
            # Log-Sum-Exp pooling (a smooth approximation to Max-Pooling)
            # LogSumExp(logits) = log(sum(exp(logits)))
            # Scaling parameter r can be tuned, we use r=1.0 here
            clip_logits = torch.logsumexp(frame_logits, dim=2)
        else:
            raise ValueError(f"Unknown pooling type: {self.pooling_type}")
            
        return clip_logits, frame_logits

class SimpleBaselineCNN(nn.Module):
    """
    A simple 1-layer baseline CNN model for comparison.
    Input shape: (B, 1, 128, W) -> Output shape: (B, num_classes)
    """
    def __init__(self, num_classes=26):
        super(SimpleBaselineCNN, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(8),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        self.fc = nn.Linear(8, num_classes)
        
    def forward(self, x):
        # x shape: (B, 1, H, W)
        x = self.conv(x)
        x = x.view(x.size(0), -1)  # Flatten: (B, 8)
        clip_logits = self.fc(x)
        return clip_logits, None

if __name__ == "__main__":
    # Test model instantiation and shapes
    model = BirdSoundCNN(num_classes=26, pooling_type='max')
    baseline = SimpleBaselineCNN(num_classes=26)
    dummy_input = torch.randn(2, 1, 128, 626)
    
    clip_out, frame_out = model(dummy_input)
    base_out, _ = baseline(dummy_input)
    print("Main Model Output Shape:", clip_out.shape)
    print("Baseline Model Output Shape:", base_out.shape)
    # Input batch size 2, 1 channel, 128 Mel-bins, 626 time frames (~10 seconds at 32kHz, hop_length=512)
    dummy_input = torch.randn(2, 1, 128, 626)
    clip_out, frame_out = model(dummy_input)
    print("Model Input Shape: ", dummy_input.shape)
    print("Clip-level Logits Shape: ", clip_out.shape)
    print("Frame-level Logits Shape:", frame_out.shape)
