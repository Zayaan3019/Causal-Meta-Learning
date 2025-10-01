"""
Causal Induction Module: NOTEARS-based differentiable causal discovery.
Discovers the underlying causal graph governing symbolic variables.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Dict, Any
from scipy.optimize import minimize
import warnings

# Suppress optimization warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)


class CausalInductionModule(nn.Module):
    """
    Differentiable causal graph discovery module based on NOTEARS.
    
    Args:
        num_symbols (int): Number of symbolic variables
        regularization_lambda (float): L1 regularization weight for sparsity
        dag_constraint_weight (float): Weight for DAG constraint
        max_iter (int): Maximum iterations for optimization
    """
    
    def __init__(
        self,
        num_symbols: int,
        regularization_lambda: float = 0.01,
        dag_constraint_weight: float = 1.0,
        max_iter: int = 100,
        tolerance: float = 1e-6,
        learning_rate: float = 0.001
    ):
        super().__init__()
        
        self.num_symbols = num_symbols
        self.regularization_lambda = regularization_lambda
        self.dag_constraint_weight = dag_constraint_weight
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.learning_rate = learning_rate
        
        # Initialize adjacency matrix as learnable parameter
        self.adjacency_matrix = nn.Parameter(
            torch.randn(num_symbols, num_symbols) * 0.1
        )
        
        # Initialize with zeros on diagonal (no self-loops)
        with torch.no_grad():
            self.adjacency_matrix.fill_diagonal_(0)
    
    def forward(self, symbols: torch.Tensor) -> torch.Tensor:
        """
        Discover causal graph from symbolic observations.
        
        Args:
            symbols: Symbolic observations [batch_size, num_symbols, symbol_dim]
            
        Returns:
            Adjacency matrix representing causal graph [num_symbols, num_symbols]
        """
        batch_size, num_symbols, symbol_dim = symbols.shape
        
        # Take mean across symbol dimension for causal discovery
        symbols_mean = symbols.mean(dim=2)  # [batch_size, num_symbols]
        
        # Optimize adjacency matrix using NOTEARS objective
        optimized_adjacency = self._notears_optimization_pytorch(symbols_mean)
        
        return optimized_adjacency
    
    def _notears_optimization_pytorch(self, X: torch.Tensor) -> torch.Tensor:
        """
        PyTorch-based NOTEARS optimization for differentiability.
        
        Args:
            X: Data matrix [batch_size, num_symbols]
            
        Returns:
            Optimized adjacency matrix
        """
        # Create a copy of adjacency matrix for optimization
        W = self.adjacency_matrix.clone()
        
        # Ensure no self-loops
        W.fill_diagonal_(0)
        
        # Optimize using gradient descent
        optimizer = torch.optim.Adam([W], lr=self.learning_rate)
        
        for iteration in range(self.max_iter):
            optimizer.zero_grad()
            
            # Compute NOTEARS objective
            loss = self._compute_notears_loss(X, W)
            
            # Backward pass
            loss.backward()
            
            # Update weights
            optimizer.step()
            
            # Ensure no self-loops after update
            with torch.no_grad():
                W.fill_diagonal_(0)
            
            # Check convergence
            if iteration > 0 and abs(loss.item() - prev_loss) < self.tolerance:
                break
            prev_loss = loss.item()
        
        # Apply final thresholding for sparsity
        with torch.no_grad():
            threshold = 0.1
            W_thresholded = W * (torch.abs(W) > threshold)
        
        return W_thresholded.detach()
    
    def _compute_notears_loss(self, X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
        """
        Compute NOTEARS loss function.
        
        Args:
            X: Data matrix [batch_size, num_symbols]
            W: Adjacency matrix [num_symbols, num_symbols]
        """
        batch_size, num_vars = X.shape
        
        # Least squares loss: ||X - XW||_F^2
        residual = X - torch.mm(X, W)
        least_squares_loss = torch.mean(residual ** 2)
        
        # L1 regularization for sparsity
        l1_penalty = self.regularization_lambda * torch.sum(torch.abs(W))
        
        # DAG constraint: h(W) = tr(e^(W◦W)) - d
        dag_penalty = self.dag_constraint_weight * self._dag_constraint_pytorch(W)
        
        total_loss = least_squares_loss + l1_penalty + dag_penalty
        
        return total_loss
    
    def _dag_constraint_pytorch(self, W: torch.Tensor) -> torch.Tensor:
        """
        Compute DAG constraint using PyTorch operations.
        
        Args:
            W: Adjacency matrix [num_symbols, num_symbols]
            
        Returns:
            DAG constraint value
        """
        num_vars = W.shape[0]
        
        # Compute W ◦ W (element-wise product)  
        W_squared = W * W
        
        # Compute matrix exponential using Taylor series
        # exp(A) = I + A + A^2/2! + A^3/3! + ...
        max_degree = 10
        exp_W = torch.eye(num_vars, device=W.device, dtype=W.dtype)
        A_power = torch.eye(num_vars, device=W.device, dtype=W.dtype)
        
        for k in range(1, max_degree + 1):
            A_power = torch.mm(A_power, W_squared) / k
            exp_W = exp_W + A_power
            
            # Early stopping if terms become negligible
            if torch.max(torch.abs(A_power)) < 1e-10:
                break
        
        # DAG constraint: tr(exp(W◦W)) - d
        constraint = torch.trace(exp_W) - num_vars
        
        return constraint ** 2  # Squared constraint for penalty
    
    def _scipy_optimization_fallback(self, symbols_mean: torch.Tensor) -> torch.Tensor:
        """
        Fallback to scipy optimization if PyTorch optimization fails.
        """
        X_np = symbols_mean.detach().cpu().numpy()
        
        def objective(W_flat):
            W = W_flat.reshape(self.num_symbols, self.num_symbols)
            
            # Least squares loss
            residual = X_np - X_np @ W
            ls_loss = np.mean(residual ** 2)
            
            # L1 regularization
            l1_reg = self.regularization_lambda * np.sum(np.abs(W))
            
            # DAG constraint (simplified)
            dag_constraint = np.sum(np.diag(np.linalg.matrix_power(W * W, self.num_symbols)))
            dag_penalty = self.dag_constraint_weight * dag_constraint ** 2
            
            return ls_loss + l1_reg + dag_penalty
        
        def objective_grad(W_flat):
            W = W_flat.reshape(self.num_symbols, self.num_symbols)
            
            # Gradients (simplified)
            grad_ls = -2 * X_np.T @ (X_np - X_np @ W)
            grad_l1 = self.regularization_lambda * np.sign(W)
            
            return (grad_ls + grad_l1).flatten()
        
        # Initialize with current adjacency matrix
        W_init = self.adjacency_matrix.detach().cpu().numpy().flatten()
        
        try:
            result = minimize(
                objective,
                W_init,
                method='L-BFGS-B',
                jac=objective_grad,
                options={'maxiter': self.max_iter, 'ftol': self.tolerance}
            )
            
            W_opt = result.x.reshape(self.num_symbols, self.num_symbols)
            
            # Remove self-loops
            np.fill_diagonal(W_opt, 0)
            
            # Apply thresholding
            threshold = 0.1
            W_opt = W_opt * (np.abs(W_opt) > threshold)
            
            return torch.tensor(W_opt, dtype=torch.float32, device=symbols_mean.device)
        
        except Exception as e:
            print(f"Scipy optimization failed: {e}")
            # Return current adjacency matrix with thresholding
            W_current = self.adjacency_matrix.clone()
            W_current.fill_diagonal_(0)
            threshold = 0.1
            return W_current * (torch.abs(W_current) > threshold)
    
    def get_causal_graph(self) -> np.ndarray:
        """Return current causal graph as numpy array."""
        with torch.no_grad():
            W = self.adjacency_matrix.clone()
            W.fill_diagonal_(0)
            return W.detach().cpu().numpy()
    
    def set_causal_graph(self, adjacency: np.ndarray):
        """Set causal graph from numpy array."""
        with torch.no_grad():
            self.adjacency_matrix.data = torch.tensor(
                adjacency, 
                dtype=torch.float32, 
                device=self.adjacency_matrix.device
            )
            self.adjacency_matrix.fill_diagonal_(0)


class LinearNOTEARS(nn.Module):
    """
    Simplified linear NOTEARS implementation for faster training.
    """
    
    def __init__(self, num_symbols: int, lambda_sparse: float = 0.01):
        super().__init__()
        self.num_symbols = num_symbols
        self.lambda_sparse = lambda_sparse
        
        # Adjacency matrix
        self.W = nn.Parameter(torch.zeros(num_symbols, num_symbols))
        
    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Args:
            X: [batch_size, num_symbols, symbol_dim] -> use mean over symbol_dim
        """
        if len(X.shape) == 3:
            X = X.mean(dim=2)  # [batch_size, num_symbols]
        
        # Ensure no self-loops
        W = self.W - torch.diag(torch.diag(self.W))
        
        # Compute loss components
        reconstruction_loss = torch.mean((X - torch.mm(X, W)) ** 2)
        sparsity_loss = self.lambda_sparse * torch.sum(torch.abs(W))
        dag_loss = self._linear_dag_constraint(W)
        
        # Store loss for logging
        self.last_loss = {
            'reconstruction': reconstruction_loss.item(),
            'sparsity': sparsity_loss.item(), 
            'dag': dag_loss.item()
        }
        
        return W
    
    def _linear_dag_constraint(self, W: torch.Tensor) -> torch.Tensor:
        """Linear approximation of DAG constraint."""
        # Use trace of W^k as approximation
        W_power = W
        trace_sum = torch.trace(W_power)
        
        for k in range(2, min(5, self.num_symbols + 1)):
            W_power = torch.mm(W_power, W)
            trace_sum = trace_sum + torch.trace(W_power) / k
        
        return trace_sum ** 2


class GraphRegularizer(nn.Module):
    """Additional regularization terms for causal graphs."""
    
    def __init__(self, num_symbols: int):
        super().__init__()
        self.num_symbols = num_symbols
    
    def compute_regularization(self, W: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute various regularization terms."""
        
        # Sparsity (L1)
        sparsity = torch.sum(torch.abs(W))
        
        # Small values penalty (encourage decisive edges)
        small_values = torch.sum(torch.exp(-torch.abs(W) * 10))
        
        # Symmetry breaking (prefer directed over bidirectional)
        symmetry_penalty = torch.sum(torch.abs(W * W.T))
        
        # Scale regularization (prevent too large values)
        scale_penalty = torch.sum(W ** 2)
        
        return {
            'sparsity': sparsity,
            'small_values': small_values,
            'symmetry': symmetry_penalty,
            'scale': scale_penalty
        }


class CausalGraphVisualizer:
    """Utility for visualizing learned causal graphs."""
    
    def __init__(self, symbol_names: Optional[list] = None):
        self.symbol_names = symbol_names or [f"S{i}" for i in range(8)]
    
    def plot_graph(self, adjacency_matrix: np.ndarray, threshold: float = 0.1, title: str = "Causal Graph"):
        """Plot causal graph using networkx."""
        try:
            import networkx as nx
            import matplotlib.pyplot as plt
            
            # Create directed graph
            G = nx.DiGraph()
            
            num_nodes = adjacency_matrix.shape[0]
            
            # Add nodes
            for i in range(num_nodes):
                G.add_node(i, name=self.symbol_names[i])
            
            # Add edges above threshold
            for i in range(num_nodes):
                for j in range(num_nodes):
                    if abs(adjacency_matrix[i, j]) > threshold:
                        G.add_edge(i, j, weight=adjacency_matrix[i, j])
            
            # Plot
            plt.figure(figsize=(10, 8))
            pos = nx.spring_layout(G, k=2, iterations=50)
            
            # Draw nodes
            nx.draw_networkx_nodes(G, pos, node_color='lightblue', 
                                 node_size=800, alpha=0.7)
            
            # Draw edges with thickness proportional to weight
            edges = G.edges(data=True)
            for (u, v, d) in edges:
                weight = abs(d['weight'])
                nx.draw_networkx_edges(G, pos, [(u, v)], 
                                     width=weight * 5, alpha=0.6,
                                     edge_color='red' if d['weight'] > 0 else 'blue')
            
            # Draw labels
            labels = {i: self.symbol_names[i] for i in range(num_nodes)}
            nx.draw_networkx_labels(G, pos, labels, font_size=12)
            
            plt.title(title)
            plt.axis('off')
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("NetworkX and matplotlib required for visualization")


# Export classes
__all__ = [
    'CausalInductionModule',
    'LinearNOTEARS', 
    'GraphRegularizer',
    'CausalGraphVisualizer'
]
