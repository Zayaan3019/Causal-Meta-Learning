"""
Metrics for evaluating CSML models including structural measures and causal accuracy.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from scipy.stats import pearsonr
from sklearn.metrics import accuracy_score, f1_score, mean_squared_error
import networkx as nx


class StructuralHammingDistance(nn.Module):
    """
    Compute Structural Hamming Distance (SHD) between two causal graphs.
    SHD counts the number of edge operations (add, delete, reverse) needed
    to transform one graph into another.
    """
    
    def __init__(self, threshold: float = 0.1):
        super().__init__()
        self.threshold = threshold
        
    def forward(self, pred_graph: torch.Tensor, true_graph: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_graph: Predicted adjacency matrix [num_nodes, num_nodes]
            true_graph: Ground truth adjacency matrix [num_nodes, num_nodes]
        """
        # Convert to binary graphs
        pred_binary = (torch.abs(pred_graph) > self.threshold).float()
        true_binary = (torch.abs(true_graph) > self.threshold).float()
        
        # Count differences
        differences = torch.sum(torch.abs(pred_binary - true_binary))
        
        return differences / 2.0  # Each edge difference is counted twice
    
    def compute_detailed(self, pred_graph: np.ndarray, true_graph: np.ndarray) -> Dict[str, int]:
        """Compute detailed SHD breakdown."""
        pred_binary = (np.abs(pred_graph) > self.threshold).astype(int)
        true_binary = (np.abs(true_graph) > self.threshold).astype(int)
        
        # Count operations
        missing_edges = 0  # Edges in true but not in pred
        extra_edges = 0    # Edges in pred but not in true
        reversed_edges = 0 # Edges with opposite direction
        
        n = pred_graph.shape[0]
        
        for i in range(n):
            for j in range(n):
                if i != j:
                    pred_ij = pred_binary[i, j]
                    pred_ji = pred_binary[j, i]
                    true_ij = true_binary[i, j]
                    true_ji = true_binary[j, i]
                    
                    # Check for missing edges
                    if true_ij == 1 and pred_ij == 0:
                        missing_edges += 1
                    
                    # Check for extra edges
                    if pred_ij == 1 and true_ij == 0:
                        extra_edges += 1
                    
                    # Check for reversed edges (only count once)
                    if (true_ij == 1 and pred_ji == 1 and pred_ij == 0 and true_ji == 0 and i < j):
                        reversed_edges += 1
        
        return {
            'missing_edges': missing_edges,
            'extra_edges': extra_edges,
            'reversed_edges': reversed_edges,
            'total_shd': missing_edges + extra_edges + reversed_edges
        }


class CausalAccuracy:
    """Compute various causal accuracy metrics."""
    
    def __init__(self, threshold: float = 0.1):
        self.threshold = threshold
    
    def edge_accuracy(self, pred_graph: np.ndarray, true_graph: np.ndarray) -> float:
        """Compute edge-wise accuracy."""
        pred_binary = (np.abs(pred_graph) > self.threshold).astype(int)
        true_binary = (np.abs(true_graph) > self.threshold).astype(int)
        
        # Flatten to treat as binary classification
        pred_flat = pred_binary.flatten()
        true_flat = true_binary.flatten()
        
        return accuracy_score(true_flat, pred_flat)
    
    def edge_f1_score(self, pred_graph: np.ndarray, true_graph: np.ndarray) -> float:
        """Compute F1 score for edge prediction."""
        pred_binary = (np.abs(pred_graph) > self.threshold).astype(int)
        true_binary = (np.abs(true_graph) > self.threshold).astype(int)
        
        pred_flat = pred_binary.flatten()
        true_flat = true_binary.flatten()
        
        return f1_score(true_flat, pred_flat, average='binary')
    
    def skeleton_accuracy(self, pred_graph: np.ndarray, true_graph: np.ndarray) -> float:
        """Compute undirected skeleton accuracy."""
        # Create undirected versions
        pred_skeleton = np.logical_or(
            np.abs(pred_graph) > self.threshold,
            np.abs(pred_graph.T) > self.threshold
        ).astype(int)
        
        true_skeleton = np.logical_or(
            np.abs(true_graph) > self.threshold,
            np.abs(true_graph.T) > self.threshold
        ).astype(int)
        
        return accuracy_score(true_skeleton.flatten(), pred_skeleton.flatten())


class InterventionAccuracy:
    """Evaluate accuracy of interventional predictions."""
    
    def __init__(self):
        pass
    
    def compute(self, pred_interventions: List[float], true_interventions: List[float]) -> Dict[str, float]:
        """
        Compute intervention prediction accuracy.
        
        Args:
            pred_interventions: List of predicted intervention outcomes
            true_interventions: List of true intervention outcomes
        """
        pred_array = np.array(pred_interventions)
        true_array = np.array(true_interventions)
        
        # Mean squared error
        mse = mean_squared_error(true_array, pred_array)
        
        # Correlation
        correlation, _ = pearsonr(pred_array, true_array)
        
        # Relative error
        relative_error = np.mean(np.abs(pred_array - true_array) / (np.abs(true_array) + 1e-8))
        
        return {
            'mse': mse,
            'correlation': correlation,
            'relative_error': relative_error,
            'rmse': np.sqrt(mse)
        }


class CounterfactualAccuracy:
    """Evaluate accuracy of counterfactual reasoning."""
    
    def __init__(self):
        pass
    
    def compute(self, pred_counterfactuals: List[float], true_counterfactuals: List[float]) -> Dict[str, float]:
        """Compute counterfactual prediction accuracy."""
        pred_array = np.array(pred_counterfactuals)
        true_array = np.array(true_counterfactuals)
        
        # Mean absolute error
        mae = np.mean(np.abs(pred_array - true_array))
        
        # Mean squared error
        mse = mean_squared_error(true_array, pred_array)
        
        # Correlation
        correlation, _ = pearsonr(pred_array, true_array)
        
        return {
            'mae': mae,
            'mse': mse,
            'correlation': correlation,
            'rmse': np.sqrt(mse)
        }


class MetaLearningMetrics:
    """Metrics specific to meta-learning evaluation."""
    
    def __init__(self):
        self.shd_metric = StructuralHammingDistance()
        self.causal_accuracy = CausalAccuracy()
        self.intervention_accuracy = InterventionAccuracy()
        self.counterfactual_accuracy = CounterfactualAccuracy()
    
    def evaluate_few_shot_adaptation(
        self, 
        support_losses: List[float], 
        query_losses: List[float],
        adaptation_steps: List[int]
    ) -> Dict[str, float]:
        """Evaluate few-shot adaptation performance."""
        
        # Learning curve analysis
        initial_loss = np.mean(support_losses[:len(support_losses)//4])
        final_loss = np.mean(support_losses[-len(support_losses)//4:])
        improvement_rate = (initial_loss - final_loss) / len(adaptation_steps)
        
        # Query performance
        query_performance = np.mean(query_losses)
        query_std = np.std(query_losses)
        
        return {
            'initial_support_loss': initial_loss,
            'final_support_loss': final_loss,
            'improvement_rate': improvement_rate,
            'query_loss_mean': query_performance,
            'query_loss_std': query_std,
            'adaptation_efficiency': improvement_rate / (initial_loss + 1e-8)
        }
    
    def compute_generalization_gap(
        self, 
        support_performance: float, 
        query_performance: float
    ) -> float:
        """Compute generalization gap between support and query performance."""
        return abs(query_performance - support_performance)


class ComprehensiveEvaluator:
    """Comprehensive evaluation suite for CSML models."""
    
    def __init__(self):
        self.shd_metric = StructuralHammingDistance()
        self.causal_accuracy = CausalAccuracy()
        self.intervention_accuracy = InterventionAccuracy()
        self.counterfactual_accuracy = CounterfactualAccuracy()
        self.meta_metrics = MetaLearningMetrics()
    
    def evaluate_full_model(
        self,
        model,
        test_tasks: List[Dict],
        device: torch.device = torch.device('cpu')
    ) -> Dict[str, Any]:
        """Comprehensive evaluation of CSML model."""
        
        results = {
            'causal_discovery': {},
            'intervention_prediction': {},
            'counterfactual_reasoning': {},
            'meta_learning': {},
            'overall': {}
        }
        
        # Collect predictions for all tasks
        all_pred_graphs = []
        all_true_graphs = []
        all_intervention_preds = []
        all_intervention_trues = []
        all_counterfactual_preds = []
        all_counterfactual_trues = []
        
        model.eval()
        with torch.no_grad():
            for task in test_tasks:
                # Get model predictions
                support_data = task['support']
                query_data = task['query']
                
                # Extract symbolic representations
                support_symbols = model.perception(support_data['inputs'].to(device))
                
                # Learn causal graph
                pred_graph = model.causal_induction(support_symbols)
                
                # Make predictions
                query_symbols = model.perception(query_data['inputs'].to(device))
                predictions = model.reasoning(query_symbols, pred_graph)
                
                # Store results based on task type
                if task['type'] == 'prediction':
                    all_pred_graphs.append(pred_graph.cpu().numpy())
                    all_true_graphs.append(task['true_graph'])
                
                elif task['type'] == 'intervention':
                    all_intervention_preds.extend(predictions.cpu().numpy().flatten())
                    all_intervention_trues.extend(task['targets'].flatten())
                
                elif task['type'] == 'counterfactual':
                    all_counterfactual_preds.extend(predictions.cpu().numpy().flatten())
                    all_counterfactual_trues.extend(task['targets'].flatten())
        
        # Compute causal discovery metrics
        if all_pred_graphs and all_true_graphs:
            shd_scores = []
            edge_accuracies = []
            skeleton_accuracies = []
            
            for pred_g, true_g in zip(all_pred_graphs, all_true_graphs):
                shd = self.shd_metric.compute_detailed(pred_g, true_g)
                shd_scores.append(shd['total_shd'])
                edge_accuracies.append(self.causal_accuracy.edge_accuracy(pred_g, true_g))
                skeleton_accuracies.append(self.causal_accuracy.skeleton_accuracy(pred_g, true_g))
            
            results['causal_discovery'] = {
                'mean_shd': np.mean(shd_scores),
                'std_shd': np.std(shd_scores),
                'mean_edge_accuracy': np.mean(edge_accuracies),
                'mean_skeleton_accuracy': np.mean(skeleton_accuracies)
            }
        
        # Compute intervention metrics
        if all_intervention_preds and all_intervention_trues:
            intervention_results = self.intervention_accuracy.compute(
                all_intervention_preds, all_intervention_trues
            )
            results['intervention_prediction'] = intervention_results
        
        # Compute counterfactual metrics
        if all_counterfactual_preds and all_counterfactual_trues:
            counterfactual_results = self.counterfactual_accuracy.compute(
                all_counterfactual_preds, all_counterfactual_trues
            )
            results['counterfactual_reasoning'] = counterfactual_results
        
        # Overall performance summary
        overall_score = 0
        metric_count = 0
        
        if 'mean_edge_accuracy' in results['causal_discovery']:
            overall_score += results['causal_discovery']['mean_edge_accuracy']
            metric_count += 1
        
        if 'correlation' in results['intervention_prediction']:
            overall_score += results['intervention_prediction']['correlation']
            metric_count += 1
        
        if 'correlation' in results['counterfactual_reasoning']:
            overall_score += results['counterfactual_reasoning']['correlation']
            metric_count += 1
        
        results['overall'] = {
            'composite_score': overall_score / max(metric_count, 1),
            'num_test_tasks': len(test_tasks)
        }
        
        return results


# Export all metrics
__all__ = [
    'StructuralHammingDistance',
    'CausalAccuracy', 
    'InterventionAccuracy',
    'CounterfactualAccuracy',
    'MetaLearningMetrics',
    'ComprehensiveEvaluator'
]
