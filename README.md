# 😊 Facial Expression Recognition with MobileNetV4

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> A deep learning project for classifying facial expressions into 6 emotion categories using **MobileNetV4** architecture.

## 📊 Results at a Glance

| Metric              | Score             |
| ------------------- | ----------------- |
| **Best Accuracy**   | 71.73%            |
| **Macro F1-Score**  | 0.70              |
| **Model Size**      | ~10.3 MB          |
| **Inference Speed** | Real-time capable |

### Training Progress

<p align="center">
  <img src="Results/continued_20260110_220419/continued_training_curves.png" alt="Training Curves" width="45%">
  <img src="Results/continued_20260110_220419/confusion_matrix.png" alt="Confusion Matrix" width="45%">
</p>

### Per-Class Performance

<p align="center">
  <img src="Results/continued_20260110_220419/per_class_accuracy.png" alt="Per-Class Accuracy" width="60%">
</p>

| Class       | Precision | Recall | F1-Score |
| ----------- | --------- | ------ | -------- |
| 😠 Angry    | 0.63      | 0.63   | 0.63     |
| 😨 Fear     | 0.59      | 0.58   | 0.58     |
| 😄 Happy    | 0.90      | 0.87   | 0.89     |
| 😐 Neutral  | 0.65      | 0.76   | 0.70     |
| 😢 Sad      | 0.65      | 0.61   | 0.63     |
| 😲 Surprise | 0.80      | 0.74   | 0.77     |

---

## 🏗️ Architecture

**MobileNetV4** is a state-of-the-art efficient architecture for mobile/edge deployment:

```
┌─────────────────────────────────────────────────────────────┐
│                  MobileNetV4 Architecture                    │
├─────────────────────────────────────────────────────────────┤
│  📥 Input: 224×224×3 RGB Image                               │
│      ↓                                                       │
│  🔧 Backbone: MobileNetV4 Conv Small (Pretrained ImageNet)   │
│      ↓                                                       │
│  📐 Classification Head:                                     │
│      Linear(hidden_dim → 128) → ReLU → Dropout(0.5)         │
│      → Linear(128 → 6)                                       │
│      ↓                                                       │
│  📤 Output: 6 Emotion Logits                                 │
└─────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

```bash
pip install -r requirements.txt
```

### Training

```bash
# Train from scratch
python train.py

# Continue training from checkpoint
python continue_training.py
```

### Generate Visualizations

```bash
# Use latest results
python visualize_results.py

# Specify results directory
python visualize_results.py --results_dir Results/20260110_204755

# Include Grad-CAM visualizations
python visualize_results.py --generate_gradcam --num_gradcam_samples 18
```

---

## 📁 Project Structure

```
PhaseII/
├── 📄 config.py              # Central configuration
├── 📄 utils.py               # Utility functions (mixup, seeding)
├── 📄 models.py              # ConvCut model definition
├── 📄 dataset.py             # FERDataset class
├── 📄 trainer.py             # Core training logic
├── 📄 train.py               # Train from scratch
├── 📄 continue_training.py   # Continue from checkpoint
├── 📄 visualize_results.py   # Generate visualizations
├── 📄 Report.md              # Detailed training report
├── 📁 unified_data/          # Dataset (6 emotion folders)
└── 📁 Results/               # Training outputs
```

---

## ⚙️ Training Configuration

### Default Parameters

```python
run_training(
    epochs=50,           # Number of epochs
    learning_rate=8e-4,  # Initial learning rate
    weight_decay=0.008,  # AdamW weight decay
    batch_size=32,       # Batch size
    mixup_alpha=0.2,     # MixUp augmentation (0 to disable)
)
```

### Two-Phase Training Strategy

This project uses a **two-phase training approach** for optimal results:

| Phase        | LR   | Mixup | Epochs | Result     |
| ------------ | ---- | ----- | ------ | ---------- |
| 1️⃣ Initial   | 8e-4 | 0.2   | 50     | 68.97%     |
| 2️⃣ Fine-tune | 4e-4 | 0.0   | 20     | **71.73%** |

> 📈 See [Report.md](Report.md) for detailed analysis of each phase.

---

## 📦 Output Files

Each training run creates a timestamped folder with:

| File                        | Description                 |
| --------------------------- | --------------------------- |
| `best_convcut_model.pth`    | Best model checkpoint       |
| `training_curves.png`       | Loss & accuracy plots       |
| `confusion_matrix.png`      | Normalized confusion matrix |
| `per_class_accuracy.png`    | Per-class accuracy chart    |
| `classification_report.txt` | Full metrics report         |

---

## 📊 Dataset

The model is trained on a unified facial expression dataset:

| Class       | Samples    | Percentage |
| ----------- | ---------- | ---------- |
| 😠 Angry    | 1,524      | 12.6%      |
| 😨 Fear     | 1,618      | 13.4%      |
| 😄 Happy    | 3,068      | 25.3%      |
| 😐 Neutral  | 2,195      | 18.1%      |
| 😢 Sad      | 2,255      | 18.6%      |
| 😲 Surprise | 1,456      | 12.0%      |
| **Total**   | **12,116** | **100%**   |

---

## 📚 Documentation

- **[Report.md](Report.md)** - Comprehensive training analysis with detailed curves, confusion patterns, and phase comparisons

---

## 🛠️ Tech Stack

- **Framework:** PyTorch 2.0+
- **Backbone:** MobileNetV4 (via timm)
- **Augmentation:** Albumentations, MixUp
- **Visualization:** Matplotlib, Seaborn, Grad-CAM

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  Made with ❤️ for Computer Vision
</p>
</CodeContent>

