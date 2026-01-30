"""
FER Dataset Module

This module contains the dataset class for Facial Expression Recognition.
"""

import os
from PIL import Image
from torch.utils.data import Dataset


class FERDataset(Dataset):
    """
    Facial Expression Recognition Dataset.
    
    Loads images from a directory organized by class folders.
    Expected directory structure:
        root_dir/
            class1/
                image1.jpg
                image2.png
                ...
            class2/
                image1.jpg
                ...
    
    Args:
        root_dir (str): Path to the root directory containing class folders
        transform (callable, optional): Optional transform to apply to images
        class_names (list): List of class names in order
    """
    def __init__(self, root_dir, transform=None, class_names=None):
        self.root_dir = root_dir
        self.transform = transform
        self.class_names = class_names
        self.images = []
        self.labels = []
        
        if class_names is None:
            raise ValueError("class_names must be provided")
        
        # Load all images and labels
        for idx, class_name in enumerate(class_names):
            class_dir = os.path.join(root_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.endswith(('.jpg', '.jpeg', '.png')):
                        self.images.append(os.path.join(class_dir, img_name))
                        self.labels.append(idx)
    
    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.images)
    
    def __getitem__(self, idx):
        """
        Retrieves a sample from the dataset.
        
        Args:
            idx (int): Index of the sample to retrieve
            
        Returns:
            tuple: (image, label) where image is the transformed image tensor
                   and label is the class index
        """
        img_path = self.images[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self):
        """
        Returns the distribution of samples across classes.
        
        Returns:
            dict: Dictionary mapping class names to sample counts
        """
        distribution = {class_name: 0 for class_name in self.class_names}
        for label in self.labels:
            distribution[self.class_names[label]] += 1
        return distribution
