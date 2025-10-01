"""
Visualization utilities for CSML models and results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Any
import pandas as pd
from pathlib import Path
import json
import cv2
from PIL import Image


class CausalGraphVisualizer:
    """Visualize causal graphs learned by CSML."""
    
    def __init__(self, symbol_names: Optional[List[str]] = None, figsize: Tuple[int, int] = (10, 8)):
        self.symbol_names = symbol_names or [f"Symbol_{i}" for i in range(8)]
        self.figsize = figsize
        
        # Set up plotting style
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")
    
    def plot_adjacency_matrix(
        self, 
        adjacency_matrix: np.ndarray, 
        title: str = "Causal Graph Adjacency Matrix",
        save_path: Optional[str] = None
    ):
        """Plot adjacency matrix as heatmap."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Create heatmap
        sns.heatmap(
            adjacency_matrix,
            annot=True,
            fmt='.3f',
            cmap='RdBu_r',
            center=0,
            square=True,
            xticklabels=self.symbol_names[:adjacency_matrix.shape[1]],
            yticklabels=self.symbol_names[:adjacency_matrix.shape[0]],
            ax=ax
        )
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('Target Variables', fontsize=12)
        ax.set_ylabel('Source Variables', fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved adjacency matrix plot to {save_path}")
        
        plt.show()
    
    def plot_graph_network(
        self, 
        adjacency_matrix: np.ndarray, 
        threshold: float = 0.1,
        title: str = "Learned Causal Graph",
        layout: str = 'spring',
        save_path: Optional[str] = None
    ):
        """Plot causal graph as network diagram."""
        # Create directed graph
        G = nx.DiGraph()
        num_nodes = adjacency_matrix.shape[0]
        
        # Add nodes
        for i in range(num_nodes):
            G.add_node(i, name=self.symbol_names[i])
        
        # Add edges above threshold
        edge_weights = []
        for i in range(num_nodes):
            for j in range(num_nodes):
                weight = adjacency_matrix[i, j]
                if abs(weight) > threshold:
                    G.add_edge(i, j, weight=weight)
                    edge_weights.append(abs(weight))
        
        # Create plot
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # Choose layout
        if layout == 'spring':
            pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        elif layout == 'circular':
            pos = nx.circular_layout(G)
        elif layout == 'shell':
            pos = nx.shell_layout(G)
        else:
            pos = nx.spring_layout(G)
        
        # Draw nodes
        nx.draw_networkx_nodes(
            G, pos, 
            node_color='lightblue',
            node_size=1500,
            alpha=0.8,
            ax=ax
        )
        
        # Draw edges with varying thickness and color based on weight
        edges = G.edges(data=True)
        if edges:
            max_weight = max(abs(d['weight']) for u, v, d in edges)
            min_weight = min(abs(d['weight']) for u, v, d in edges)
            
            for (u, v, d) in edges:
                weight = d['weight']
                abs_weight = abs(weight)
                
                # Normalize width
                if max_weight > min_weight:
                    width = 1 + 4 * (abs_weight - min_weight) / (max_weight - min_weight)
                else:
                    width = 3
                
                # Color based on sign
                edge_color = 'red' if weight > 0 else 'blue'
                
                nx.draw_networkx_edges(
                    G, pos, [(u, v)],
                    width=width,
                    alpha=0.7,
                    edge_color=edge_color,
                    arrowsize=20,
                    ax=ax
                )
        
        # Draw labels
        labels = {i: self.symbol_names[i] for i in range(num_nodes)}
        nx.draw_networkx_labels(G, pos, labels, font_size=10, font_weight='bold', ax=ax)
        
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.axis('off')
        
        # Add legend
        red_line = plt.Line2D([0], [0], color='red', linewidth=3, alpha=0.7)
        blue_line = plt.Line2D([0], [0], color='blue', linewidth=3, alpha=0.7)
        ax.legend([red_line, blue_line], ['Positive Effect', 'Negative Effect'], loc='upper right')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved network plot to {save_path}")
        
        plt.show()
    
    def compare_graphs(
        self, 
        true_graph: np.ndarray, 
        predicted_graph: np.ndarray,
        threshold: float = 0.1,
        save_path: Optional[str] = None
    ):
        """Compare true vs predicted causal graphs."""
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        
        # True graph
        sns.heatmap(
            true_graph, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, ax=ax1, cbar_kws={'shrink': 0.8}
        )
        ax1.set_title('True Causal Graph', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Target Variables')
        ax1.set_ylabel('Source Variables')
        
        # Predicted graph
        sns.heatmap(
            predicted_graph, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, ax=ax2, cbar_kws={'shrink': 0.8}
        )
        ax2.set_title('Predicted Causal Graph', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Target Variables')
        ax2.set_ylabel('')
        
        # Difference
        diff = predicted_graph - true_graph
        sns.heatmap(
            diff, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            square=True, ax=ax3, cbar_kws={'shrink': 0.8}
        )
        ax3.set_title('Difference (Predicted - True)', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Target Variables')
        ax3.set_ylabel('')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved comparison plot to {save_path}")
        
        plt.show()


class TrainingVisualizer:
    """Visualize training progress and metrics."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        plt.style.use('seaborn-v0_8')
    
    def plot_training_curves(
        self, 
        train_losses: List[float], 
        val_losses: List[float],
        title: str = "Training Progress",
        save_path: Optional[str] = None
    ):
        """Plot training and validation loss curves."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        epochs = range(1, len(train_losses) + 1)
        
        ax.plot(epochs, train_losses, 'b-', label='Training Loss', linewidth=2)
        ax.plot(epochs, val_losses, 'r-', label='Validation Loss', linewidth=2)
        
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.legend(fontsize=12)
        ax.grid(True, alpha=0.3)
        
        # Add minimum validation loss annotation
        min_val_epoch = np.argmin(val_losses) + 1
        min_val_loss = min(val_losses)
        ax.annotate(
            f'Min Val Loss: {min_val_loss:.4f}\nEpoch: {min_val_epoch}',
            xy=(min_val_epoch, min_val_loss),
            xytext=(min_val_epoch + len(epochs) * 0.1, min_val_loss + max(val_losses) * 0.1),
            arrowprops=dict(arrowstyle='->', color='red', alpha=0.7),
            fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7)
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved training curves to {save_path}")
        
        plt.show()
    
    def plot_metrics_dashboard(
        self, 
        metrics_history: Dict[str, List[float]],
        save_path: Optional[str] = None
    ):
        """Plot a dashboard of multiple metrics."""
        num_metrics = len(metrics_history)
        cols = min(3, num_metrics)
        rows = (num_metrics + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
        if num_metrics == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes if hasattr(axes, '__iter__') else [axes]
        else:
            axes = axes.flatten()
        
        for i, (metric_name, values) in enumerate(metrics_history.items()):
            ax = axes[i]
            epochs = range(1, len(values) + 1)
            ax.plot(epochs, values, linewidth=2, marker='o', markersize=4)
            ax.set_title(f'{metric_name}', fontsize=14, fontweight='bold')
            ax.set_xlabel('Epoch')
            ax.set_ylabel(metric_name)
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(num_metrics, len(axes)):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved metrics dashboard to {save_path}")
        
        plt.show()


class ResultsVisualizer:
    """Visualize evaluation results and model predictions."""
    
    def __init__(self, figsize: Tuple[int, int] = (10, 6)):
        self.figsize = figsize
        plt.style.use('seaborn-v0_8')
    
    def plot_prediction_scatter(
        self, 
        true_values: List[float], 
        predicted_values: List[float],
        task_types: Optional[List[str]] = None,
        title: str = "Predictions vs Ground Truth",
        save_path: Optional[str] = None
    ):
        """Plot scatter plot of predictions vs ground truth."""
        fig, ax = plt.subplots(figsize=self.figsize)
        
        if task_types:
            # Color by task type
            unique_types = list(set(task_types))
            colors = plt.cm.Set1(np.linspace(0, 1, len(unique_types)))
            
            for i, task_type in enumerate(unique_types):
                mask = np.array(task_types) == task_type
                ax.scatter(
                    np.array(true_values)[mask], 
                    np.array(predicted_values)[mask],
                    c=[colors[i]], 
                    label=task_type, 
                    alpha=0.7,
                    s=50
                )
        else:
            ax.scatter(true_values, predicted_values, alpha=0.7, s=50)
        
        # Perfect prediction line
        min_val = min(min(true_values), min(predicted_values))
        max_val = max(max(true_values), max(predicted_values))
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        ax.set_xlabel('True Values', fontsize=12)
        ax.set_ylabel('Predicted Values', fontsize=12)
        ax.set_title(title, fontsize=16, fontweight='bold')
        
        if task_types:
            ax.legend()
        
        ax.grid(True, alpha=0.3)
        
        # Calculate and display R²
        correlation_matrix = np.corrcoef(true_values, predicted_values)
        r_squared = correlation_matrix[0, 1] ** 2
        ax.text(0.05, 0.95, f'R² = {r_squared:.3f}', transform=ax.transAxes, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor="yellow", alpha=0.7),
                fontsize=12)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved prediction scatter plot to {save_path}")
        
        plt.show()
    
    def plot_task_performance(
        self, 
        performance_by_task: Dict[str, Dict[str, float]],
        save_path: Optional[str] = None
    ):
        """Plot performance metrics by task type."""
        # Prepare data
        task_types = list(performance_by_task.keys())
        metrics = list(next(iter(performance_by_task.values())).keys())
        
        # Create DataFrame for easier plotting
        data = []
        for task_type in task_types:
            for metric in metrics:
                data.append({
                    'Task Type': task_type,
                    'Metric': metric,
                    'Value': performance_by_task[task_type][metric]
                })
        
        df = pd.DataFrame(data)
        
        # Create subplots for each metric
        num_metrics = len(metrics)
        fig, axes = plt.subplots(1, num_metrics, figsize=(5 * num_metrics, 6))
        if num_metrics == 1:
            axes = [axes]
        
        for i, metric in enumerate(metrics):
            metric_data = df[df['Metric'] == metric]
            sns.barplot(
                data=metric_data, 
                x='Task Type', 
                y='Value', 
                ax=axes[i],
                palette='viridis'
            )
            axes[i].set_title(f'{metric}', fontsize=14, fontweight='bold')
            axes[i].set_xlabel('Task Type')
            axes[i].set_ylabel(metric)
            axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved task performance plot to {save_path}")
        
        plt.show()
    
    def plot_ablation_study(
        self, 
        ablation_results: Dict[str, Dict[str, float]],
        baseline_name: str = 'Full Model',
        save_path: Optional[str] = None
    ):
        """Plot ablation study results."""
        # Prepare data
        models = list(ablation_results.keys())
        metrics = list(next(iter(ablation_results.values())).keys())
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        x = np.arange(len(models))
        width = 0.8 / len(metrics)
        
        for i, metric in enumerate(metrics):
            values = [ablation_results[model][metric] for model in models]
            bars = ax.bar(x + i * width, values, width, label=metric, alpha=0.8)
            
            # Highlight baseline
            if baseline_name in models:
                baseline_idx = models.index(baseline_name)
                bars[baseline_idx].set_edgecolor('red')
                bars[baseline_idx].set_linewidth(3)
        
        ax.set_xlabel('Model Variants', fontsize=12)
        ax.set_ylabel('Performance', fontsize=12)
        ax.set_title('Ablation Study Results', fontsize=16, fontweight='bold')
        ax.set_xticks(x + width * (len(metrics) - 1) / 2)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved ablation study plot to {save_path}")
        
        plt.show()


class SymbolicRepresentationVisualizer:
    """Visualize symbolic representations learned by the perception module."""
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        self.figsize = figsize
        
    def plot_symbol_evolution(
        self, 
        symbols_over_time: List[np.ndarray],
        symbol_names: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ):
        """Plot how symbolic representations evolve over training."""
        num_symbols = symbols_over_time[0].shape[1]
        symbol_names = symbol_names or [f"Symbol_{i}" for i in range(num_symbols)]
        
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        axes = axes.flatten()
        
        for i in range(min(8, num_symbols)):
            ax = axes[i]
            
            # Extract values for this symbol over time
            symbol_values = [symbols[0, i, :] for symbols in symbols_over_time]
            symbol_array = np.array(symbol_values)
            
            # Plot each dimension
            for dim in range(symbol_array.shape[1]):
                ax.plot(symbol_array[:, dim], alpha=0.7, linewidth=1)
            
            ax.set_title(f'{symbol_names[i]}', fontsize=12, fontweight='bold')
            ax.set_xlabel('Training Step')
            ax.set_ylabel('Symbol Value')
            ax.grid(True, alpha=0.3)
        
        # Hide unused subplots
        for i in range(min(8, num_symbols), 8):
            axes[i].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved symbol evolution plot to {save_path}")
        
        plt.show()
    
    def plot_symbol_correlation_matrix(
        self, 
        symbols: np.ndarray,
        symbol_names: Optional[List[str]] = None,
        save_path: Optional[str] = None
    ):
        """Plot correlation matrix between symbols."""
        # Flatten symbols and compute correlation
        batch_size, num_symbols, symbol_dim = symbols.shape
        symbols_flat = symbols.reshape(batch_size, num_symbols * symbol_dim)
        
        correlation_matrix = np.corrcoef(symbols_flat.T)
        
        # Create labels for each symbol dimension
        symbol_names = symbol_names or [f"S{i}" for i in range(num_symbols)]
        labels = []
        for i, name in enumerate(symbol_names):
            for dim in range(symbol_dim):
                labels.append(f"{name}_{dim}")
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        im = ax.imshow(correlation_matrix, cmap='RdBu_r', vmin=-1, vmax=1)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Correlation', rotation=270, labelpad=20)
        
        ax.set_title('Symbol Correlation Matrix', fontsize=16, fontweight='bold')
        ax.set_xlabel('Symbol Dimensions')
        ax.set_ylabel('Symbol Dimensions')
        
        # Set ticks (show only every few labels to avoid clutter)
        step = max(1, len(labels) // 20)
        tick_positions = range(0, len(labels), step)
        ax.set_xticks(tick_positions)
        ax.set_yticks(tick_positions)
        ax.set_xticklabels([labels[i] for i in tick_positions], rotation=45, ha='right')
        ax.set_yticklabels([labels[i] for i in tick_positions])
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved symbol correlation matrix to {save_path}")
        
        plt.show()


def create_results_report(
    results: Dict[str, Any],
    output_dir: str,
    model_name: str = "CSML"
):
    """Create comprehensive results report with visualizations."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Initialize visualizers
    graph_viz = CausalGraphVisualizer()
    results_viz = ResultsVisualizer()
    
    # Generate plots
    plots_generated = []
    
    # 1. Performance by task type
    if 'task_performance' in results:
        save_path = output_path / 'task_performance.png'
        results_viz.plot_task_performance(
            results['task_performance'],
            save_path=str(save_path)
        )
        plots_generated.append('task_performance.png')
    
    # 2. Prediction scatter plot
    if 'predictions' in results and 'ground_truth' in results:
        save_path = output_path / 'predictions_scatter.png'
        results_viz.plot_prediction_scatter(
            results['ground_truth'],
            results['predictions'],
            task_types=results.get('task_types'),
            save_path=str(save_path)
        )
        plots_generated.append('predictions_scatter.png')
    
    # 3. Causal graph visualization
    if 'learned_graph' in results:
        save_path = output_path / 'causal_graph.png'
        graph_viz.plot_graph_network(
            results['learned_graph'],
            save_path=str(save_path)
        )
        plots_generated.append('causal_graph.png')
    
    # 4. Training curves
    if 'training_history' in results:
        save_path = output_path / 'training_curves.png'
        training_viz = TrainingVisualizer()
        training_viz.plot_training_curves(
            results['training_history'].get('train_loss', []),
            results['training_history'].get('val_loss', []),
            save_path=str(save_path)
        )
        plots_generated.append('training_curves.png')
    
    # Create summary report
    report_data = {
        'model_name': model_name,
        'generated_plots': plots_generated,
        'results_summary': results,
        'timestamp': pd.Timestamp.now().isoformat()
    }
    
    with open(output_path / 'results_summary.json', 'w') as f:
        json.dump(report_data, f, indent=2, default=str)
    
    print(f"Results report created in {output_path}")
    print(f"Generated {len(plots_generated)} plots")


# Export classes and functions
__all__ = [
    'CausalGraphVisualizer',
    'TrainingVisualizer',
    'ResultsVisualizer',
    'SymbolicRepresentationVisualizer',
    'create_results_report'
]
