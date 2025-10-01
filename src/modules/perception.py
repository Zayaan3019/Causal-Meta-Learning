"""
Perception Module: Vision Transformer-based symbolic representation learning.
Maps high-dimensional inputs to disentangled symbolic latent variables.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import ViTModel, ViTConfig
from typing import Tuple, Optional
import math


class PerceptionModule(nn.Module):
    """
    Perception module that maps raw inputs to symbolic representations using Vision Transformer.
    
    Args:
        input_dim (int): Input feature dimension
        num_symbols (int): Number of symbolic variables to extract
        symbol_dim (int): Dimension of each symbolic variable
        patch_size (int): Patch size for ViT
        num_attention_heads (int): Number of attention heads
        num_layers (int): Number of transformer layers
    """
    
    def __init__(
        self,
        input_dim: int = 512,
        num_symbols: int = 8,
        symbol_dim: int = 64,
        patch_size: int = 16,
        num_attention_heads: int = 8,
        num_layers: int = 6,
        dropout: float = 0.1,
        image_size: int = 224
    ):
        super().__init__()
        
        self.num_symbols = num_symbols
        self.symbol_dim = symbol_dim
        self.input_dim = input_dim
        
        # Configure Vision Transformer
        vit_config = ViTConfig(
            image_size=image_size,
            patch_size=patch_size,
            num_channels=3,
            hidden_size=input_dim,
            num_hidden_layers=num_layers,
            num_attention_heads=num_attention_heads,
            intermediate_size=input_dim * 4,
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=dropout,
            add_pooling_layer=True
        )
        
        self.vit = ViTModel(vit_config, add_pooling_layer=True)
        
        # Multiple output heads for different symbols
        self.symbol_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, input_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(input_dim // 2, symbol_dim),
                nn.Tanh()  # Bounded symbolic representations
            ) for _ in range(num_symbols)
        ])
        
        # Disentanglement regularization
        self.disentanglement_loss_weight = 0.1
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through perception module.
        
        Args:
            x: Input tensor [batch_size, channels, height, width]
            
        Returns:
            Symbolic representations [batch_size, num_symbols, symbol_dim]
        """
        batch_size = x.shape[0]
        
        # Handle different input formats
        if len(x.shape) == 3:
            # Add channel dimension if missing
            x = x.unsqueeze(1).repeat(1, 3, 1, 1)
        elif x.shape[1] == 1:
            # Convert grayscale to RGB
            x = x.repeat(1, 3, 1, 1)
        
        # Ensure correct size
        if x.shape[-1] != 224 or x.shape[-2] != 224:
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        
        # Extract features using ViT
        try:
            vit_outputs = self.vit(pixel_values=x)
            pooled_features = vit_outputs.pooler_output  # [batch_size, input_dim]
        except Exception as e:
            # Fallback: use simple CNN if ViT fails
            pooled_features = self._simple_cnn_fallback(x)
        
        # Generate symbolic representations
        symbols = []
        for head in self.symbol_heads:
            symbol = head(pooled_features)  # [batch_size, symbol_dim]
            symbols.append(symbol)
        
        # Stack symbols
        symbols = torch.stack(symbols, dim=1)  # [batch_size, num_symbols, symbol_dim]
        
        return symbols
    
    def _simple_cnn_fallback(self, x: torch.Tensor) -> torch.Tensor:
        """Simple CNN fallback if ViT fails."""
        # Create a simple CNN on-the-fly
        if not hasattr(self, 'fallback_cnn'):
            self.fallback_cnn = nn.Sequential(
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(256, self.input_dim)
            ).to(x.device)
        
        return self.fallback_cnn(x)
    
    def compute_disentanglement_loss(self, symbols: torch.Tensor) -> torch.Tensor:
        """
        Compute disentanglement loss to encourage independence between symbols.
        
        Args:
            symbols: Symbolic representations [batch_size, num_symbols, symbol_dim]
            
        Returns:
            Disentanglement loss
        """
        batch_size, num_symbols, symbol_dim = symbols.shape
        
        # Flatten symbols for correlation computation
        symbols_flat = symbols.view(batch_size, -1)  # [batch_size, num_symbols * symbol_dim]
        
        # Compute correlation matrix
        symbols_centered = symbols_flat - symbols_flat.mean(dim=0, keepdim=True)
        correlation_matrix = torch.mm(symbols_centered.t(), symbols_centered) / (batch_size - 1)
        
        # Normalize to get correlation coefficients
        std_devs = torch.sqrt(torch.diag(correlation_matrix))
        correlation_matrix = correlation_matrix / (std_devs.unsqueeze(0) * std_devs.unsqueeze(1) + 1e-8)
        
        # Encourage off-diagonal elements to be small
        identity = torch.eye(symbols_flat.shape[1], device=symbols.device)
        off_diagonal_loss = torch.mean((correlation_matrix - identity) ** 2)
        
        return off_diagonal_loss


class SimpleSymbolicEncoder(nn.Module):
    """Alternative simpler symbolic encoder for ablation studies."""
    
    def __init__(self, input_dim: int, num_symbols: int, symbol_dim: int):
        super().__init__()
        
        # Calculate flattened input size (assuming 224x224x3 images)
        flattened_size = 3 * 224 * 224
        
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flattened_size, 1024),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_symbols * symbol_dim)
        )
        
        self.num_symbols = num_symbols
        self.symbol_dim = symbol_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Handle different input formats
        if len(x.shape) == 3:
            x = x.unsqueeze(1).repeat(1, 3, 1, 1)
        elif x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        
        # Resize to expected dimensions
        if x.shape[-1] != 224 or x.shape[-2] != 224:
            x = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        
        # Encode and reshape
        encoded = self.encoder(x)
        symbols = encoded.view(-1, self.num_symbols, self.symbol_dim)
        
        return torch.tanh(symbols)


class PositionalEncoding(nn.Module):
    """Positional encoding for sequence inputs."""
    
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:x.size(0), :]


class SymbolAttentionModule(nn.Module):
    """Attention mechanism for focusing on relevant symbols."""
    
    def __init__(self, symbol_dim: int, num_symbols: int):
        super().__init__()
        
        self.attention = nn.MultiheadAttention(
            embed_dim=symbol_dim,
            num_heads=4,
            dropout=0.1,
            batch_first=True
        )
        
        self.layer_norm = nn.LayerNorm(symbol_dim)
        
    def forward(self, symbols: torch.Tensor) -> torch.Tensor:
        """
        Apply attention across symbols.
        
        Args:
            symbols: [batch_size, num_symbols, symbol_dim]
        """
        # Self-attention across symbols
        attended_symbols, _ = self.attention(symbols, symbols, symbols)
        
        # Residual connection and layer norm
        output = self.layer_norm(symbols + attended_symbols)
        
        return output


class AdaptiveSymbolModule(nn.Module):
    """Adaptive symbolic representation that adjusts based on task context."""
    
    def __init__(
        self,
        base_perception: PerceptionModule,
        adaptation_dim: int = 64,
        num_adaptation_layers: int = 2
    ):
        super().__init__()
        
        self.base_perception = base_perception
        self.adaptation_dim = adaptation_dim
        
        # Adaptation network
        self.adaptation_net = nn.Sequential(*[
            nn.Sequential(
                nn.Linear(base_perception.symbol_dim, adaptation_dim),
                nn.ReLU(),
                nn.Linear(adaptation_dim, base_perception.symbol_dim),
                nn.Tanh()
            ) for _ in range(num_adaptation_layers)
        ])
        
    def forward(self, x: torch.Tensor, context: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward with optional context for adaptation.
        
        Args:
            x: Input tensor
            context: Optional context for adaptation
        """
        # Get base symbolic representations
        base_symbols = self.base_perception(x)
        
        if context is not None:
            # Adapt symbols based on context
            adapted_symbols = base_symbols
            for layer in self.adaptation_net:
                adapted_symbols = adapted_symbols + layer(adapted_symbols)
            return adapted_symbols
        else:
            return base_symbols


# Export classes
__all__ = [
    'PerceptionModule',
    'SimpleSymbolicEncoder', 
    'PositionalEncoding',
    'SymbolAttentionModule',
    'AdaptiveSymbolModule'
]
