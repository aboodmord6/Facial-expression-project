import torch
import torch.nn as nn
import timm


class ConvCut(nn.Module):
    """MobileNetV4 Hybrid Medium for Facial Expression Recognition"""
    def __init__(self, num_classes=7):
        super().__init__()
        
        # Load pretrained MobileNetV4 Hybrid Medium without classification head
        self.backbone = timm.create_model(
            'mobilenetv4_hybrid_medium.e500_r224_in1k', 
            pretrained=True, 
            num_classes=0  # Remove classification head, get features
        )
        # Freeze backbone parameters
        # for param in self.backbone.parameters():
        #     param.requires_grad = False
        
        # Get actual feature dimension with dummy forward pass
        self.backbone.eval()  # Set to eval mode for dummy forward
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 224, 224)
            feat = self.backbone(dummy)
            hidden_dim = feat.shape[1]
        self.backbone.train()  # Set back to train mode
        
        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 1024),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(1024, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

    
    def forward(self, x):
        # Extract features (global pooled)
        features = self.backbone(x)
        # Classify
        return self.head(features)
