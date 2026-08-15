"""
CRNN + Attention model architecture for wake word detection.
Migrated to PyTorch to support native Windows NVIDIA GPU training.
"""

import torch
import torch.nn as nn
from utils.audio_utils import load_config
from utils.logger import get_logger

logger = get_logger("model.arch")

class SeparableConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super().__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size, padding=padding, groups=in_channels, bias=False)
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        
    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x

class WakeWordAdvanced(nn.Module):
    """
    Advanced Conformer-inspired wake word detection model in PyTorch.
    Input: (B, time_steps, n_mels, 1)
    """
    def __init__(self, config_path="config.yaml"):
        super().__init__()
        self.config = load_config(config_path)
        
        # Feature Extraction
        self.conv1 = SeparableConv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.act1 = nn.SiLU()
        self.pool1 = nn.MaxPool2d((2, 2))
        self.drop1 = nn.Dropout(0.1)
        
        self.conv2 = SeparableConv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.act2 = nn.SiLU()
        self.pool2 = nn.MaxPool2d((2, 2))
        self.drop2 = nn.Dropout(0.1)
        
        self.conv3 = SeparableConv2d(128, 256, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.act3 = nn.SiLU()
        self.pool3 = nn.MaxPool2d((2, 1))
        self.drop3 = nn.Dropout(0.1)
        
        # Projection
        # 80 mels -> /2 -> 40 -> /2 -> 20 -> /1 -> 20
        self.proj = nn.Linear(256 * 20, 128)
        self.proj_act = nn.SiLU()
        
        # Self Attention
        self.attention = nn.MultiheadAttention(embed_dim=128, num_heads=4, dropout=0.2, batch_first=True)
        self.layer_norm = nn.LayerNorm(128, eps=1e-6)
        
        # Classification Head
        self.fc1 = nn.Linear(128, 128)
        self.fc1_act = nn.SiLU()
        self.final_drop = nn.Dropout(0.4)
        self.output = nn.Linear(128, 1)

    def forward(self, x):
        # Allow (B, T, F, 1) exactly as TF data generator provides
        if x.dim() == 4 and x.shape[-1] == 1:
            x = x.permute(0, 3, 1, 2) # (B, 1, T, F)
            
        x = self.drop1(self.pool1(self.act1(self.bn1(self.conv1(x)))))
        x = self.drop2(self.pool2(self.act2(self.bn2(self.conv2(x)))))
        x = self.drop3(self.pool3(self.act3(self.bn3(self.conv3(x)))))
        
        # x is (B, Channels, Time, Freq)
        B, C, T, F = x.shape
        x = x.permute(0, 2, 1, 3).contiguous() # (B, Time, Channels, Freq)
        x = x.view(B, T, C * F)
        
        x = self.proj_act(self.proj(x))
        
        attn_out, _ = self.attention(x, x, x)
        x = self.layer_norm(x + attn_out)
        
        # Global Average Pooling over time
        x = x.mean(dim=1)
        
        x = self.final_drop(self.fc1_act(self.fc1(x)))
        x = self.output(x)
        
        return torch.sigmoid(x)

def build_crnn_attention_model(config_path: str = "config.yaml") -> nn.Module:
    model = WakeWordAdvanced(config_path)
    logger.info(f"PyTorch Advanced Model built: {sum(p.numel() for p in model.parameters() if p.requires_grad):,} parameters")
    return model
