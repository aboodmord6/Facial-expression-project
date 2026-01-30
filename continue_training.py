"""
Continue training from a checkpoint.

Usage:
    python continue_training.py

Before running, update CHECKPOINT_PATH below to your checkpoint location.
"""
import torch
from trainer import run_training

# ==================== CONFIGURATION ====================

# Path to the checkpoint to continue from
CHECKPOINT_PATH = r"C:\Users\diaazein\Desktop\CV_project\PhaseII\Results\20260116_220603\best_convcut_model.pth"


if __name__ == '__main__':
    run_training(
        epochs=50,
        learning_rate=1e-3,  # Lower LR for fine-tuning
        weight_decay=0.01,
        batch_size=32,
        class_weights=torch.tensor([1.0,1.0,1.0,1.0,1.0,1.0,1.0]),
        mixup_alpha=0.2,  # No mixup for fine-tuning
        checkpoint_path=CHECKPOINT_PATH,
        results_prefix='continued_New_',
    )
