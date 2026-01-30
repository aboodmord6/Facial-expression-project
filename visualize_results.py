"""
Visualization script for model results.

Usage:
    python visualize_results.py                          # Uses latest results directory
    python visualize_results.py --results_dir Results/20260110_123456
    python visualize_results.py --generate_gradcam       # Also generate Grad-CAM visualizations
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from PIL import Image
import os
from tqdm import tqdm
import argparse

from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

from config import DATA_DIR, RESULTS_DIR, NUM_CLASSES, IMG_SIZE, CLASS_NAMES, get_val_transform
from models import ConvCut
from dataset import FERDataset
from utils import get_latest_results_dir


def plot_confusion_matrix(labels, predictions, save_dir):
    """Generate and save confusion matrix."""
    cm = confusion_matrix(labels, predictions)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_normalized, annot=True, fmt='.2f', cmap='Blues', 
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        cbar_kws={'label': 'Normalized Accuracy'},
        linewidths=0.5, linecolor='gray'
    )
    plt.xlabel('Predicted Label', fontsize=13, fontweight='bold')
    plt.ylabel('True Label', fontsize=13, fontweight='bold')
    plt.title('Conv-Cut Confusion Matrix', fontsize=15, fontweight='bold', pad=15)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Confusion matrix saved to {save_dir}")


def plot_per_class_accuracy(labels, predictions, save_dir):
    """Generate per-class accuracy bar plot."""
    cm = confusion_matrix(labels, predictions)
    per_class_acc = cm.diagonal() / cm.sum(axis=1) * 100
    
    plt.figure(figsize=(12, 6))
    colors = plt.cm.viridis(np.linspace(0, 1, len(CLASS_NAMES)))
    bars = plt.bar(CLASS_NAMES, per_class_acc, color=colors, edgecolor='black', linewidth=1.5)
    
    for bar, acc in zip(bars, per_class_acc):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{acc:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.xlabel('Emotion Class', fontsize=13, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=13, fontweight='bold')
    plt.title('Per-Class Accuracy', fontsize=15, fontweight='bold', pad=15)
    plt.ylim(0, 105)
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'per_class_accuracy.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Per-class accuracy plot saved to {save_dir}")


def generate_gradcam(model, dataset, device, save_dir, num_samples=12):
    """Generate Grad-CAM visualizations for sample images."""
    print("\nGenerating Grad-CAM visualizations...")
    
    target_layers = [model.backbone.blocks[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)
    
    samples_per_class = num_samples // len(CLASS_NAMES)
    selected_indices = []
    
    for class_idx in range(len(CLASS_NAMES)):
        class_indices = [i for i, label in enumerate(dataset.labels) if label == class_idx]
        selected = np.random.choice(class_indices, min(samples_per_class, len(class_indices)), replace=False)
        selected_indices.extend(selected)
    
    num_rows = len(CLASS_NAMES)
    num_cols = samples_per_class
    
    fig, axes = plt.subplots(num_rows, num_cols * 2, figsize=(num_cols * 4, num_rows * 2))
    model.eval()
    
    for idx, sample_idx in enumerate(tqdm(selected_indices, desc="Generating Grad-CAMs")):
        img_tensor, label = dataset[sample_idx]
        img_path = dataset.images[sample_idx]
        img_tensor = img_tensor.unsqueeze(0).to(device)
        
        with torch.no_grad():
            output = model(img_tensor)
            pred = output.argmax(dim=1).item()
        
        targets = [ClassifierOutputTarget(pred)]
        grayscale_cam = cam(input_tensor=img_tensor, targets=targets)[0]
        
        img = Image.open(img_path).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))
        img_np = np.array(img) / 255.0
        
        visualization = show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
        
        row = idx // samples_per_class
        col = (idx % samples_per_class) * 2
        
        if num_rows == 1:
            axes[col].imshow(img)
            axes[col].axis('off')
            axes[col].set_title(f'True: {CLASS_NAMES[label]}\nPred: {CLASS_NAMES[pred]}', 
                               fontsize=9, fontweight='bold')
            axes[col + 1].imshow(visualization)
            axes[col + 1].axis('off')
            axes[col + 1].set_title('Grad-CAM', fontsize=9, fontweight='bold')
        else:
            axes[row, col].imshow(img)
            axes[row, col].axis('off')
            axes[row, col].set_title(f'True: {CLASS_NAMES[label]}\nPred: {CLASS_NAMES[pred]}', 
                                    fontsize=9, fontweight='bold')
            axes[row, col + 1].imshow(visualization)
            axes[row, col + 1].axis('off')
            axes[row, col + 1].set_title('Grad-CAM', fontsize=9, fontweight='bold')
    
    plt.suptitle('Grad-CAM Attention Maps', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'gradcam_visualizations.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Grad-CAM visualizations saved to {save_dir}")


def load_or_generate_predictions(results_dir):
    """Load predictions from file or generate them if missing."""
    predictions_path = os.path.join(results_dir, 'predictions.npy')
    labels_path = os.path.join(results_dir, 'labels.npy')
    model_path = os.path.join(results_dir, 'best_convcut_model.pth')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file 'best_convcut_model.pth' not found in {results_dir}")
    
    if os.path.exists(predictions_path) and os.path.exists(labels_path):
        print("✓ Found existing predictions, loading...")
        predictions = np.load(predictions_path)
        labels = np.load(labels_path)
        print(f"✓ Loaded {len(predictions)} predictions")
        return predictions, labels, None
    
    print("⚠ Predictions not found, generating from model...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    model = ConvCut(num_classes=NUM_CLASSES).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("✓ Model loaded successfully")
    
    full_dataset = FERDataset(DATA_DIR, transform=get_val_transform(), class_names=CLASS_NAMES)
    
    train_size = int(0.8 * len(full_dataset))
    torch.manual_seed(42)
    indices = torch.randperm(len(full_dataset)).tolist()
    val_indices = indices[train_size:]
    
    print(f"✓ Validation dataset: {len(val_indices)} images")
    
    predictions = []
    labels = []
    
    print("Generating predictions...")
    with torch.no_grad():
        for idx in tqdm(val_indices, desc="Evaluating"):
            img, label = full_dataset[idx]
            img = img.unsqueeze(0).to(device)
            
            output = model(img)
            pred = output.argmax(dim=1).item()
            
            predictions.append(pred)
            labels.append(label)
    
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    np.save(predictions_path, predictions)
    np.save(labels_path, labels)
    print(f"✓ Generated and saved {len(predictions)} predictions")
    
    return predictions, labels, model


def main():
    parser = argparse.ArgumentParser(description='Generate visualizations from training results')
    parser.add_argument('--results_dir', type=str, default=None,
                       help='Path to results directory (default: uses most recent in Results/)')
    parser.add_argument('--generate_gradcam', action='store_true', 
                       help='Generate Grad-CAM visualizations (slower)')
    parser.add_argument('--num_gradcam_samples', type=int, default=12,
                       help='Number of samples for Grad-CAM visualization')
    args = parser.parse_args()
    
    if args.results_dir is None:
        results_dir = get_latest_results_dir(RESULTS_DIR)
        if results_dir is None:
            print("Error: No results directories found in 'PhaseII/Results/'")
            print("Please run the training script first or specify --results_dir manually")
            return
        print(f"Auto-detected latest results directory: {results_dir}")
    else:
        results_dir = args.results_dir
        print(f"Using specified results directory: {results_dir}")
    
    if not os.path.exists(results_dir):
        print(f"Error: Results directory '{results_dir}' does not exist!")
        return
    
    print(f"Loading results from: {results_dir}")
    
    predictions, labels, loaded_model = load_or_generate_predictions(results_dir)
    
    print("\nGenerating visualizations...")
    plot_confusion_matrix(labels, predictions, results_dir)
    plot_per_class_accuracy(labels, predictions, results_dir)
    
    if args.generate_gradcam:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if loaded_model is None:
            print("\nLoading model for Grad-CAM...")
            model_path = os.path.join(results_dir, 'best_convcut_model.pth')
            model = ConvCut(num_classes=NUM_CLASSES).to(device)
            model.load_state_dict(torch.load(model_path, map_location=device))
            model.eval()
            print("✓ Model loaded successfully")
        else:
            model = loaded_model
            print("\n✓ Reusing loaded model for Grad-CAM")
        
        dataset = FERDataset(DATA_DIR, transform=get_val_transform(), class_names=CLASS_NAMES)
        print(f"✓ Dataset loaded: {len(dataset)} images")
        
        generate_gradcam(model, dataset, device, results_dir, args.num_gradcam_samples)
    
    print(f"\n{'='*60}")
    print("All visualizations saved successfully!")
    print(f"Results directory: {results_dir}")
    print('='*60)


if __name__ == '__main__':
    main()
