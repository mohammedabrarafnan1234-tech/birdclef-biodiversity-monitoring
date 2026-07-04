#!/usr/bin/env python3
import os
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torch.nn as nn
# pyrefly: ignore [missing-import]
import torch.optim as optim
# pyrefly: ignore [missing-import]
from torch.utils.data import DataLoader
from dataset import BirdSpectrogramDataset
from model import BirdSoundCNN

def compute_f1_metrics(all_preds, all_targets):
    """
    Computes micro-averaged Precision, Recall, and F1 score for multi-label classification.
    """
    preds_bin = (all_preds >= 0.5).float()
    
    tp = (preds_bin * all_targets).sum().item()
    fp = (preds_bin * (1 - all_targets)).sum().item()
    fn = ((1 - preds_bin) * all_targets).sum().item()
    
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    
    return precision, recall, f1

def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct_predictions = 0
    total_elements = 0

    for inputs, targets in dataloader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        # Zero the parameter gradients
        optimizer.zero_grad()

        # Forward pass
        clip_logits, _ = model(inputs)
        loss = criterion(clip_logits, targets)

        # Backward pass + optimize
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * inputs.size(0)
        
        preds = (clip_logits > 0.0).float()
        correct_predictions += (preds == targets).sum().item()
        total_elements += targets.numel()

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = correct_predictions / total_elements
    return epoch_loss, epoch_acc

def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct_predictions = 0
    total_elements = 0
    
    all_probs = []
    all_targets = []

    with torch.no_grad():
        for inputs, targets in dataloader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            clip_logits, _ = model(inputs)
            loss = criterion(clip_logits, targets)

            running_loss += loss.item() * inputs.size(0)
            preds = (clip_logits > 0.0).float()
            correct_predictions += (preds == targets).sum().item()
            total_elements += targets.numel()
            
            # Save probabilities and targets for F1 metrics
            probs = torch.sigmoid(clip_logits)
            all_probs.append(probs)
            all_targets.append(targets)

    epoch_loss = running_loss / len(dataloader.dataset)
    epoch_acc = correct_predictions / total_elements
    
    # Compute F1 scores
    all_probs = torch.cat(all_probs, dim=0)
    all_targets = torch.cat(all_targets, dim=0)
    precision, recall, f1 = compute_f1_metrics(all_probs, all_targets)
    
    return epoch_loss, epoch_acc, precision, recall, f1

def train_model(train_df, val_df, num_classes=26, epochs=5, batch_size=8, lr=0.001, pooling_type='max', model_save_path='models/best_model.pth', model_instance=None):
    # Detect GPU / MPS (Mac Apple Silicon GPU) / CPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
        
    print(f"Training on device: {device}")

    # Setup datasets and dataloaders
    train_dataset = BirdSpectrogramDataset(train_df, num_classes=num_classes)
    val_dataset = BirdSpectrogramDataset(val_df, num_classes=num_classes)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    if model_instance is None:
        model = BirdSoundCNN(num_classes=num_classes, pooling_type=pooling_type)
    else:
        model = model_instance
    model = model.to(device)

    # Multi-label loss function
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float('inf')
    os.makedirs(os.path.dirname(model_save_path) or '.', exist_ok=True)
    
    # History tracking
    history = {
        'train_loss': [], 'train_acc': [],
        'val_loss': [], 'val_acc': [],
        'val_precision': [], 'val_recall': [], 'val_f1': []
    }

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, precision, recall, f1 = validate_epoch(model, val_loader, criterion, device)

        print(f"Epoch {epoch}/{epochs}:")
        print(f"  Train Loss: {train_loss:.4f} | Train Element-wise Acc: {train_acc*100:.2f}%")
        print(f"  Val Loss:   {val_loss:.4f} | Val Element-wise Acc:   {val_acc*100:.2f}%")
        print(f"  Val Precision: {precision*100:.2f}% | Val Recall: {recall*100:.2f}% | Val F1-Score: {f1*100:.2f}%")

        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_precision'].append(precision)
        history['val_recall'].append(recall)
        history['val_f1'].append(f1)

        # Save checkpoint if it has lowest validation loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), model_save_path)
            print(f"  -> Saved new best model checkpoint to {model_save_path}")

    print("Training finished.")
    return model, history

if __name__ == "__main__":
    print("This script is meant to be imported. To run an end-to-end demo, execute 'run_pipeline.py'.")
