"""
Core training logic - used by both train.py and continue_training.py
"""
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report
from datetime import datetime
from tqdm import tqdm

from config import (
    DATA_DIR, RESULTS_DIR, NUM_CLASSES, CLASS_NAMES,
    DEFAULT_BATCH_SIZE, DEFAULT_LEARNING_RATE, DEFAULT_WEIGHT_DECAY,
    get_train_transform, get_val_transform
)
from models import ConvCut
from dataset import FERDataset
from utils import set_seed, mixup_data, mixup_criterion, count_parameters


def create_data_loaders(batch_size=DEFAULT_BATCH_SIZE, num_workers_train=6, num_workers_val=3):
    """Create train and validation data loaders with proper split."""
    train_dataset_full = FERDataset(DATA_DIR, transform=get_train_transform(), class_names=CLASS_NAMES)
    val_dataset_full = FERDataset(DATA_DIR, transform=get_val_transform(), class_names=CLASS_NAMES)
    
    total_size = len(train_dataset_full)
    train_size = int(0.8 * total_size)
    
    torch.manual_seed(42)
    indices = torch.randperm(total_size).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:]
    
    train_dataset = torch.utils.data.Subset(train_dataset_full, train_indices)
    val_dataset = torch.utils.data.Subset(val_dataset_full, val_indices)
    
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers_train, pin_memory=True, persistent_workers=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers_val, pin_memory=True, persistent_workers=True
    )
    
    return train_loader, val_loader


def train_one_epoch(model, train_loader, criterion, optimizer, device, mixup_alpha=0.2):
    """Train for one epoch. Returns (avg_loss, accuracy)."""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(train_loader, desc='Training')
    for images, labels in pbar:
        images, labels = images.to(device), labels.to(device)
        
        mixed_images, labels_a, labels_b, lam = mixup_data(images, labels, alpha=mixup_alpha)
        
        optimizer.zero_grad()
        outputs = model(mixed_images)
        loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()
        
        pbar.set_postfix({'loss': f'{total_loss/len(pbar):.4f}', 'acc': f'{100.*correct/total:.2f}%'})
    
    return total_loss / len(train_loader), 100. * correct / total


def validate(model, val_loader, criterion, device):
    """Validate model. Returns (avg_loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc='Validation'):
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    return total_loss / len(val_loader), 100. * correct / total


def get_predictions(model, data_loader, device):
    """Get predictions and labels from a data loader."""
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in tqdm(data_loader, desc='Generating predictions'):
            images = images.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    return np.array(all_preds), np.array(all_labels)


def save_training_curves(train_losses, val_losses, train_accs, val_accs, save_path, title_suffix=''):
    """Save training curves plot."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(train_losses, label='Train Loss', linewidth=2)
    ax1.plot(val_losses, label='Val Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title(f'Training and Validation Loss{title_suffix}', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    ax2.plot(train_accs, label='Train Accuracy', linewidth=2)
    ax2.plot(val_accs, label='Val Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title(f'Training and Validation Accuracy{title_suffix}', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def save_results(model, val_loader, device, results_dir, best_val_acc, class_names, checkpoint_info=None):
    """Generate predictions, save classification report and predictions."""
    preds, labels = get_predictions(model, val_loader, device)
    
    report = classification_report(labels, preds, target_names=class_names)
    print('\nClassification Report:')
    print(report)
    
    with open(os.path.join(results_dir, 'classification_report.txt'), 'w') as f:
        if checkpoint_info:
            f.write(f'Continued Training from: {checkpoint_info["path"]}\n')
            f.write(f'Additional epochs: {checkpoint_info["epochs"]}\n\n')
        f.write('Classification Report\n')
        f.write('='*50 + '\n')
        f.write(report)
        f.write(f'\n\nBest Validation Accuracy: {best_val_acc:.2f}%\n')
    
    np.save(os.path.join(results_dir, 'predictions.npy'), preds)
    np.save(os.path.join(results_dir, 'labels.npy'), labels)


def run_training(
    epochs,
    learning_rate=DEFAULT_LEARNING_RATE,
    weight_decay=DEFAULT_WEIGHT_DECAY,
    batch_size=DEFAULT_BATCH_SIZE,
    class_weights=None,
    label_smoothing=0.1,
    mixup_alpha=0.2,
    checkpoint_path=None,
    results_prefix=''):
    """
    Main training function.
    
    Args:
        epochs: Number of epochs to train
        learning_rate: Learning rate
        weight_decay: Weight decay for AdamW
        batch_size: Batch size
        class_weights: Optional tensor of class weights
        label_smoothing: Label smoothing value
        mixup_alpha: MixUp alpha (0 to disable)
        checkpoint_path: Path to load checkpoint from (for continue training)
        results_prefix: Prefix for results directory (e.g., 'continued_')
    
    Returns:
        Path to results directory
    """
    set_seed(42)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_results_dir = os.path.join(RESULTS_DIR, f'{results_prefix}{timestamp}')
    os.makedirs(run_results_dir, exist_ok=True)
    
    print(f'Using device: {device}')
    if checkpoint_path:
        print(f'Loading checkpoint: {checkpoint_path}')
    print(f'Results will be saved to: {run_results_dir}')
    
    train_loader, val_loader = create_data_loaders(batch_size=batch_size)
    print(f'Train samples: {len(train_loader.dataset)}')
    print(f'Val samples: {len(val_loader.dataset)}')
    
    model = ConvCut(num_classes=NUM_CLASSES).to(device)
    
    if checkpoint_path:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print('Checkpoint loaded successfully!')
    
    total_params, trainable_params = count_parameters(model)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')
    
    if class_weights is None:
        class_weights = torch.tensor([1.8, 1.7, 1.0, 1.3, 1.4, 1.1, 1.2]).to(device)
    else:
        class_weights = class_weights.to(device)
    
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate, weight_decay=weight_decay
    )
    
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.8, patience=5, min_lr=1e-5
    )
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    best_val_acc = 0.0
    
    for epoch in range(epochs):
        print(f'\nEpoch {epoch+1}/{epochs}')
        
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, mixup_alpha
        )
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        scheduler.step(val_loss)
        
        current_lr = optimizer.param_groups[0]["lr"]
        print(f'Train Loss={train_loss:.4f}, Train Acc={train_acc:.2f}%, '
              f'Val Loss={val_loss:.4f}, Val Acc={val_acc:.2f}%, LR={current_lr:.2e}')
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(run_results_dir, 'best_convcut_model.pth'))
            print(f'Best model saved with val_acc={best_val_acc:.2f}%')
    
    print(f'\nTraining completed! Best Val Acc: {best_val_acc:.2f}%')
    
    title_suffix = ' (Continued)' if checkpoint_path else ''
    save_training_curves(
        train_losses, val_losses, train_accs, val_accs,
        os.path.join(run_results_dir, 'training_curves.png'),
        title_suffix
    )
    
    model.load_state_dict(torch.load(os.path.join(run_results_dir, 'best_convcut_model.pth')))
    
    checkpoint_info = {'path': checkpoint_path, 'epochs': epochs} if checkpoint_path else None
    save_results(model, val_loader, device, run_results_dir, best_val_acc, CLASS_NAMES, checkpoint_info)
    
    print(f'\nAll results saved to: {run_results_dir}')
    return run_results_dir
