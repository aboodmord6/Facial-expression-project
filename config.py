"""
Central configuration for the FER project.
All shared constants and paths go here.
"""
import os
from torchvision import transforms

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = r"C:\Users\diaazein\Desktop\CV_project\PhaseII\dataflow\Ferdata" #os.path.join(SCRIPT_DIR, 'unified_data')
RESULTS_DIR = os.path.join(SCRIPT_DIR, 'Results')

# Model settings
NUM_CLASSES = 7
IMG_SIZE = 224
CLASS_NAMES = ['angry', "disgust", 'fear', 'happy', 'neutral', 'sad', 'surprise']

# Training defaults
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 8e-4
DEFAULT_WEIGHT_DECAY = 0.008

# ImageNet normalization
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_train_transform():
    """Returns training data transform with augmentation."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=20),
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.2)),
    ])


def get_val_transform():
    """Returns validation/test data transform (no augmentation)."""
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
