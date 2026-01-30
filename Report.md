# Facial Expression Recognition Training Report

**Date:** January 10, 2026  
**Model:** ConvCut (MobileNetV4 Hybrid Small backbone)  
**Task:** 6-class Facial Expression Recognition  
**Classes:** angry, fear, happy, neutral, sad, surprise

---

## Overview

This report documents a two-phase training experiment for facial expression recognition. The first phase trained the model from scratch with data augmentation (mixup). The second phase continued training from the best checkpoint with mixup removed and a lower learning rate.

---

## Phase 1: Initial Training

**Run ID:** `20260110_204755`

### Configuration

| Parameter       | Value |
| --------------- | ----- |
| Epochs          | 50    |
| Learning Rate   | 8e-4  |
| Weight Decay    | 0.008 |
| Batch Size      | 32    |
| Mixup Alpha     | 0.2   |
| Label Smoothing | 0.1   |

### Model Architecture

- **Backbone:** MobileNetV4 Conv Small (`mobilenetv4_conv_small.e2400_r224_in1k`), pretrained on ImageNet
- **Classification Head:** Linear(hidden_dim → 128) → ReLU → Dropout(0.5) → Linear(128 → 6)
- **Input Size:** 224×224×3

### Training Curves Analysis

![Training Curves Phase 1](Results/20260110_204755/training_curves.png)

**Loss Curves:**

- Training loss started at ~1.8 and decreased steadily to ~1.1 by epoch 50
- Validation loss started at ~1.5 and decreased to ~1.1-1.2
- There is a noticeable spike in training loss around epoch 45, which recovered quickly (likely due to learning rate scheduler or random batch variation)
- The gap between training and validation loss is relatively small, indicating mixup helped prevent severe overfitting

**Accuracy Curves:**

- Training accuracy started at ~20% and increased to ~70%
- Validation accuracy started at ~30% and increased to ~69%
- Training accuracy consistently higher than validation accuracy (expected behavior)
- The curves show smooth progression with no major oscillations

### Final Results

**Best Validation Accuracy:** 68.97%

### Per-Class Performance (Phase 1)

![Per-Class Accuracy](Results/20260110_204755/per_class_accuracy.png)

| Class    | Precision | Recall | F1-Score | Accuracy |
| -------- | --------- | ------ | -------- | -------- |
| angry    | 0.58      | 0.61   | 0.59     | 60.8%    |
| fear     | 0.60      | 0.47   | 0.53     | 46.9%    |
| happy    | 0.91      | 0.86   | 0.88     | 85.9%    |
| neutral  | 0.62      | 0.72   | 0.67     | 71.8%    |
| sad      | 0.59      | 0.64   | 0.61     | 63.7%    |
| surprise | 0.75      | 0.70   | 0.72     | 70.3%    |

**Observations:**

- **Happy** had the highest performance (85.9% accuracy, 0.91 precision) - this is a distinct expression that is easier to classify
- **Fear** had the lowest performance (46.9% accuracy, 0.47 recall) - fear is often confused with other negative emotions
- **Neutral** had good recall (0.72) but lower precision (0.62) - model tends to over-predict neutral

### Confusion Matrix Analysis (Phase 1)

![Confusion Matrix](Results/20260110_204755/confusion_matrix.png)

**Key Confusion Patterns:**

- Fear is frequently misclassified as sad (20%) and angry (15%)
- Angry and sad have notable confusion with each other
- Happy has minimal confusion with other classes
- Neutral is often confused with sad (15%) and happy (6%)
- Surprise shows some confusion with fear (11%)

---

## Phase 2: Continued Training

**Run ID:** `continued_20260110_220419`

### Configuration Changes

| Parameter     | Phase 1 | Phase 2                        | Change             |
| ------------- | ------- | ------------------------------ | ------------------ |
| Epochs        | 50      | 20 (additional)                | -                  |
| Learning Rate | 8e-4    | **4e-4**                       | Reduced by 50%     |
| Weight Decay  | 0.008   | 0.01                           | Slightly increased |
| Batch Size    | 32      | 32                             | Same               |
| Mixup Alpha   | 0.2     | **0.0**                        | Removed            |
| Class Weights | [1.5, 1.4, 1.0, 1.2, 1.3, 1.0]    | [1.5, 1.4, 1.0, 1.2, 1.3, 1.0] | Added              |

**Rationale for Changes:**

- **Lower LR (4e-4):** Fine-tuning from a trained checkpoint benefits from smaller learning rate to avoid destroying learned features
- **Mixup Removed (0.0):** Allows the model to learn exact class boundaries instead of interpolated samples
- **Class Weights Added:** Increased weight for underperforming classes (angry: 1.5, fear: 1.4, sad: 1.3) to address class imbalance

### Training Curves Analysis (Continued)

![Training Curves Phase 2](Results/continued_20260110_220419/continued_training_curves.png)

**Loss Curves:**

- Training loss started at ~1.2 (continuing from Phase 1) and decreased to ~0.8
- Validation loss remained relatively stable around 1.1-1.2
- **Critical observation:** Around epoch 17-20, training loss dropped significantly while validation loss started rising - a classic sign of overfitting beginning
- The gap between training and validation loss widened compared to Phase 1

**Accuracy Curves:**

- Training accuracy started at ~68% and increased to ~80%
- Validation accuracy started at ~68% and reached ~71-72%
- The widening gap between training and validation accuracy indicates the model started memorizing training data

### Final Results

**Best Validation Accuracy:** 71.73%

**Improvement from Phase 1:** +2.76 percentage points (68.97% → 71.73%)

### Per-Class Performance Comparison

| Class    | Phase 1 Recall | Phase 2 Recall | Change |
| -------- | -------------- | -------------- | ------ |
| angry    | 0.61           | 0.63           | +0.02  |
| fear     | 0.47           | 0.58           | +0.11  |
| happy    | 0.86           | 0.87           | +0.01  |
| neutral  | 0.72           | 0.76           | +0.04  |
| sad      | 0.64           | 0.61           | -0.03  |
| surprise | 0.70           | 0.74           | +0.04  |

| Class    | Phase 1 F1 | Phase 2 F1 | Change |
| -------- | ---------- | ---------- | ------ |
| angry    | 0.59       | 0.63       | +0.04  |
| fear     | 0.53       | 0.58       | +0.05  |
| happy    | 0.88       | 0.89       | +0.01  |
| neutral  | 0.67       | 0.70       | +0.03  |
| sad      | 0.61       | 0.63       | +0.02  |
| surprise | 0.72       | 0.77       | +0.05  |

**Improvements:**

- Fear improved the most (+0.11 recall, +0.05 F1) - class weights helped
- Surprise improved well (+0.04 recall, +0.05 F1)
- All classes except sad improved in F1-score
- Macro avg F1 improved from 0.67 to 0.70

**Slight Regression:**

- Sad recall decreased slightly (-0.03), but F1 still improved

---

## Summary of What Happened

### Phase 1 (Initial Training)

1. Model trained from scratch for 50 epochs with mixup augmentation
2. Achieved 68.97% validation accuracy
3. Training was relatively stable with small train-val gap
4. Fear class performed poorly (46.9% accuracy)
5. Happy class performed best (85.9% accuracy)

### Phase 2 (Continued Training)

1. Loaded best checkpoint from Phase 1
2. Reduced learning rate from 8e-4 to 4e-4 for fine-tuning
3. Removed mixup augmentation (alpha = 0)
4. Added class weights to address class imbalance
5. Trained for additional 20 epochs
6. Achieved 71.73% validation accuracy (+2.76% improvement)
7. Fear class improved significantly (+11% recall)
8. Signs of overfitting appeared around epoch 17-20 (training loss diverging from validation loss)

### Overall Outcome

| Metric              | Phase 1 | Phase 2 | Change |
| ------------------- | ------- | ------- | ------ |
| Best Val Accuracy   | 68.97%  | 71.73%  | +2.76% |
| Macro Avg Precision | 0.67    | 0.70    | +0.03  |
| Macro Avg Recall    | 0.67    | 0.70    | +0.03  |
| Macro Avg F1        | 0.67    | 0.70    | +0.03  |
| Weighted Avg F1     | 0.69    | 0.72    | +0.03  |

The continued training successfully improved model performance. Removing mixup and using a lower learning rate allowed the model to fine-tune more precisely on the actual class distributions. The class weights helped improve performance on previously underperforming classes (especially fear).

---

## Files Generated

### Phase 1 (`Results/20260110_204755/`)

- `best_convcut_model.pth` - Best model checkpoint
- `training_curves.png` - Loss and accuracy curves
- `confusion_matrix.png` - Normalized confusion matrix
- `per_class_accuracy.png` - Bar chart of per-class accuracy
- `classification_report.txt` - Full classification report
- `predictions.npy` - Model predictions
- `labels.npy` - Ground truth labels

### Phase 2 (`Results/continued_20260110_220419/`)

- `best_convcut_model.pth` - Best model checkpoint (improved)
- `continued_training_curves.png` - Loss and accuracy curves
- `classification_report.txt` - Full classification report
- `predictions.npy` - Model predictions
- `labels.npy` - Ground truth labels

---

## Dataset Information

- **Total Validation Samples:** 12,116
- **Class Distribution in Validation Set:**
  - angry: 1,524 samples
  - fear: 1,618 samples
  - happy: 3,068 samples (largest class)
  - neutral: 2,195 samples
  - sad: 2,255 samples
  - surprise: 1,456 samples
