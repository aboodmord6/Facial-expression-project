"""
Train the ConvCut model from scratch.

Usage:
    python train.py
"""
from trainer import run_training


if __name__ == '__main__':
    run_training(
        epochs=50,
        learning_rate=8e-4,
        weight_decay=0.008,
        batch_size=32,
        mixup_alpha=0,
    )
