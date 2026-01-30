"""
Utility functions for training.
"""
import os
import torch
import numpy as np


def set_seed(seed=42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def mixup_data(x, y, alpha=0.2):
    """Apply MixUp augmentation to batch."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Compute MixUp loss."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def get_latest_results_dir(results_base):
    """Find the most recent results directory."""
    if not os.path.exists(results_base):
        return None
    
    subdirs = [d for d in os.listdir(results_base) 
               if os.path.isdir(os.path.join(results_base, d))]
    
    if not subdirs:
        return None
    
    subdirs.sort(reverse=True)
    return os.path.join(results_base, subdirs[0])


def count_parameters(model):
    """Returns (total_params, trainable_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
