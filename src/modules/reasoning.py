"""
Reasoning Module: Graph Convolutional Network for structured reasoning.
Performs message passing on the induced causal graph to make predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, global_mean_pool, global_max_pool, global_add_pool
from torch_geometric.data import Data, Batch
from typing import Optional, List, Dict, Any
import copy
import numpy as np


class ReasoningModule(nn.Module):
    """
    Graph-based reasoning module using Graph Convolutional Networks.
    
    Args:
        symbol_dim (int): Dimension of symbolic representations
        hidden_dim (int): Hidden dimension for GCN layers
        num_layers (int): Number of GCN layers
        num_symbols (int): Number of symbolic variables
        output_dim (int): Output dimension
        dropout (float): Dropout probability
        use_attention (bool): Whether to use Graph Attention Networks
    """
    
    def __init__(
        self,
        symbol_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        num_symbols: int = 8,
        output_dim: int = 1,
        dropout: float = 0.1,
        use_attention: bool = False,
        pooling: str = 'mean',  # 'mean', 'max', 'sum'
        activation: str = 'relu'
    ):
        super().__init__()
        
        self.symbol_dim = symbol_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_symbols = num_symbols
        self.output_dim = output_dim
        self.use_attention = use_attention
        self.pooling = pooling
        
        # Input projection
        self.input_proj = nn.Linear(symbol_dim, hidden_dim)
        
        # Graph convolution layers
        self.gconv_layers = nn.ModuleList()
        
        for i in range(num_layers):
            input_dim = hidden_dim
            
            if use_attention:
                layer = GATConv(
                    input_dim,
                    hidden_dim,
                    heads=4,
                    dropout=dropout,
                    concat=False
                )
            else:
                layer = GCNConv(input_dim, hidden_dim)
                
            self.gconv_layers.append(layer)
        
        # Layer normalization
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        else:
            self.activation = nn.ReLU()
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Output layers
        self.output_layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            self.activation,
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            self.activation,
            nn.Linear(hidden_dim // 4, output_dim)
        )
        
    def forward(self, symbols: torch.Tensor, adjacency_matrix: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through reasoning module.
        
        Args:
            symbols: Symbolic representations [batch_size, num_symbols, symbol_dim]
            adjacency_matrix: Causal graph adjacency matrix [num_symbols, num_symbols]
            
        Returns:
            Predictions [batch_size, output_dim]
        """
        batch_size = symbols.shape[0]
        device = symbols.device
        
        # Handle edge case where adjacency matrix is all zeros
        if torch.sum(torch.abs(adjacency_matrix)) < 1e-6:
            # Create identity connections if no edges
            adjacency_matrix = torch.eye(self.num_symbols, device=device) * 0.1
        
        # Convert to PyTorch Geometric format
        graph_data_list = []
        
        for b in range(batch_size):
            # Node features
            node_features = self.input_proj(symbols[b])  # [num_symbols, hidden_dim]
            
            # Create edge indices and weights from adjacency matrix
            edge_indices, edge_weights = self._adjacency_to_edge_list(adjacency_matrix)
            
            # Create graph data
            graph_data = Data(
                x=node_features,
                edge_index=edge_indices.to(device),
                edge_attr=edge_weights.to(device) if len(edge_weights) > 0 else None,
                batch=torch.zeros(self.num_symbols, dtype=torch.long, device=device)
            )
            graph_data_list.append(graph_data)
        
        # Batch graphs
        try:
            batched_graph = Batch.from_data_list(graph_data_list)
        except Exception:
            # Fallback: process each graph separately
            outputs = []
            for graph_data in graph_data_list:
                output = self._process_single_graph(graph_data)
                outputs.append(output)
            return torch.stack(outputs)
        
        # Graph convolution layers
        x = batched_graph.x
        edge_index = batched_graph.edge_index
        edge_attr = batched_graph.edge_attr
        batch = batched_graph.batch
        
        # Apply GCN layers
        for i, (gconv, norm) in enumerate(zip(self.gconv_layers, self.layer_norms)):
            residual = x
            
            # Graph convolution
            if self.use_attention:
                x = gconv(x, edge_index)
            else:
                if edge_attr is not None and hasattr(gconv, 'edge_weight'):
                    x = gconv(x, edge_index, edge_weight=edge_attr)
                else:
                    x = gconv(x, edge_index)
            
            # Normalization and activation
            x = norm(x)
            x = self.activation(x)
            x = self.dropout(x)
            
            # Residual connection (if dimensions match)
            if residual.shape == x.shape:
                x = x + residual
        
        # Graph-level pooling
        x = self._apply_pooling(x, batch)
        
        # Final prediction layers
        output = self.output_layers(x)  # [batch_size, output_dim]
        
        return output
    
    def _adjacency_to_edge_list(self, adjacency_matrix: torch.Tensor, threshold: float = 0.01) -> tuple:
        """Convert adjacency matrix to edge list format."""
        edge_indices = []
        edge_weights = []
        
        num_nodes = adjacency_matrix.shape[0]
        
        # Extract edges above threshold
        for i in range(num_nodes):
            for j in range(num_nodes):
                weight = adjacency_matrix[i, j]
                if abs(weight) > threshold:
                    edge_indices.append([i, j])
                    edge_weights.append(float(weight))
        
        # If no edges found, add self-loops
        if len(edge_indices) == 0:
            for i in range(num_nodes):
                edge_indices.append([i, i])
                edge_weights.append(1.0)
        
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor(edge_weights, dtype=torch.float32)
        
        return edge_index, edge_weight
    
    def _apply_pooling(self, x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Apply graph-level pooling."""
        if self.pooling == 'mean':
            return global_mean_pool(x, batch)
        elif self.pooling == 'max':
            return global_max_pool(x, batch)
        elif self.pooling == 'sum':
            return global_add_pool(x, batch)
        else:
            return global_mean_pool(x, batch)
    
    def _process_single_graph(self, graph_data: Data) -> torch.Tensor:
        """Process a single graph (fallback method)."""
        x = graph_data.x
        edge_index = graph_data.edge_index
        edge_attr = graph_data.edge_attr
        
        # Apply GCN layers
        for i, (gconv, norm) in enumerate(zip(self.gconv_layers, self.layer_norms)):
            residual = x
            
            if self.use_attention:
                x = gconv(x, edge_index)
            else:
                x = gconv(x, edge_index)
            
            x = norm(x)
            x = self.activation(x)
            x = self.dropout(x)
            
            if residual.shape == x.shape:
                x = x + residual
        
        # Global pooling (mean over all nodes)
        x = torch.mean(x, dim=0, keepdim=True)
        
        # Final prediction
        output = self.output_layers(x)
        
        return output.squeeze(0)
    
    def clone(self) -> 'ReasoningModule':
        """Create a deep copy for meta-learning adaptation."""
        return copy.deepcopy(self)
    
    def adapt(self, loss: torch.Tensor, learning_rate: float):
        """Adapt parameters using gradients (for MAML-style meta-learning)."""
        try:
            # Compute gradients
            gradients = torch.autograd.grad(
                loss, 
                self.parameters(), 
                create_graph=True, 
                retain_graph=True,
                allow_unused=True
            )
            
            # Update parameters
            with torch.no_grad():
                for param, grad in zip(self.parameters(), gradients):
                    if grad is not None:
                        param.data = param.data - learning_rate * grad
                        
        except Exception as e:
            print(f"Adaptation failed: {e}")
            # Fallback: no adaptation


class MultiTaskReasoningModule(nn.Module):
    """Reasoning module that handles multiple task types."""
    
    def __init__(
        self,
        symbol_dim: int,
        hidden_dim: int,
        num_layers: int = 3,
        num_symbols: int = 8,
        task_types: List[str] = ['prediction', 'intervention', 'counterfactual'],
        **kwargs
    ):
        super().__init__()
        
        self.task_types = task_types
        
        # Shared reasoning backbone
        self.shared_reasoning = ReasoningModule(
            symbol_dim=symbol_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_symbols=num_symbols,
            output_dim=hidden_dim,  # Output features for task heads
            **kwargs
        )
        
        # Task-specific prediction heads
        self.task_heads = nn.ModuleDict()
        for task_type in task_types:
            self.task_heads[task_type] = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim // 2, 1)
            )
    
    def forward(self, symbols: torch.Tensor, adjacency_matrix: torch.Tensor, task_type: str) -> torch.Tensor:
        """Forward pass for specific task type."""
        # Shared reasoning
        shared_features = self.shared_reasoning(symbols, adjacency_matrix)
        
        # Task-specific prediction
        if task_type in self.task_heads:
            output = self.task_heads[task_type](shared_features)
        else:
            # Default to first task head
            task_type = list(self.task_heads.keys())[0]
            output = self.task_heads[task_type](shared_features)
        
        return output


class CausalReasoningModule(ReasoningModule):
    """Specialized reasoning module for causal inference tasks."""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # Additional layers for causal reasoning
        self.intervention_layer = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.counterfactual_layer = nn.Linear(self.hidden_dim, self.hidden_dim)
    
    def forward_with_intervention(
        self, 
        symbols: torch.Tensor, 
        adjacency_matrix: torch.Tensor,
        intervention_mask: Optional[torch.Tensor] = None,
        intervention_values: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Forward pass with causal interventions (do-calculus).
        
        Args:
            symbols: Symbolic representations
            adjacency_matrix: Causal graph  
            intervention_mask: Boolean mask for intervened variables
            intervention_values: Values to set for intervened variables
        """
        if intervention_mask is not None and intervention_values is not None:
            # Apply interventions to symbols
            modified_symbols = symbols.clone()
            modified_symbols[:, intervention_mask] = intervention_values
            
            # Remove incoming edges to intervened variables (graph surgery)
            modified_adjacency = adjacency_matrix.clone()
            modified_adjacency[:, intervention_mask] = 0
            
            return super().forward(modified_symbols, modified_adjacency)
        else:
            return super().forward(symbols, adjacency_matrix)
    
    def forward_counterfactual(
        self,
        symbols: torch.Tensor,
        adjacency_matrix: torch.Tensor, 
        counterfactual_evidence: Dict[str, torch.Tensor]
    ) -> torch.Tensor:
        """Forward pass for counterfactual reasoning."""
        # This is a simplified counterfactual implementation
        # In practice, this would involve more complex causal reasoning
        
        # Apply counterfactual modifications
        modified_symbols = symbols.clone()
        
        if 'symbol_changes' in counterfactual_evidence:
            changes = counterfactual_evidence['symbol_changes']
            for symbol_idx, new_value in changes.items():
                modified_symbols[:, symbol_idx] = new_value
        
        return super().forward(modified_symbols, adjacency_matrix)


class AttentionBasedReasoning(nn.Module):
    """Attention-based reasoning without explicit graph structure."""
    
    def __init__(
        self,
        symbol_dim: int,
        hidden_dim: int,
        num_symbols: int,
        num_heads: int = 8,
        num_layers: int = 3,
        output_dim: int = 1
    ):
        super().__init__()
        
        self.symbol_dim = symbol_dim
        self.hidden_dim = hidden_dim
        self.num_symbols = num_symbols
        
        # Input projection
        self.input_proj = nn.Linear(symbol_dim, hidden_dim)
        
        # Multi-head attention layers
        self.attention_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=0.1,
                batch_first=True
            ) for _ in range(num_layers)
        ])
        
        # Layer norms
        self.layer_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim) for _ in range(num_layers)
        ])
        
        # Output layers
        self.output_layers = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim)
        )
    
    def forward(self, symbols: torch.Tensor, adjacency_matrix: torch.Tensor = None) -> torch.Tensor:
        """
        Forward pass using attention mechanism.
        Note: adjacency_matrix is ignored in this implementation.
        """
        batch_size = symbols.shape[0]
        
        # Project symbols to hidden dimension
        x = self.input_proj(symbols)  # [batch_size, num_symbols, hidden_dim]
        
        # Apply attention layers
        for attention, norm in zip(self.attention_layers, self.layer_norms):
            residual = x
            
            # Self-attention
            attended, _ = attention(x, x, x)
            
            # Residual connection and normalization
            x = norm(attended + residual)
        
        # Global pooling (mean over symbols)
        pooled = torch.mean(x, dim=1)  # [batch_size, hidden_dim]
        
        # Final prediction
        output = self.output_layers(pooled)  # [batch_size, output_dim]
        
        return output


# Export classes
__all__ = [
    'ReasoningModule',
    'MultiTaskReasoningModule',
    'CausalReasoningModule', 
    'AttentionBasedReasoning'
]
