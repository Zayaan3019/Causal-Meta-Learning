"""
Evaluation script for trained CSML models.
"""

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import numpy as np
from pathlib import Path
import sys
import json
import argparse
from typing import Dict, List, Any, Optional

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.models.csml_model import CSMLModel, BaselineModel, CSMLPredictor
from src.utils.data import create_dataloaders
from src.utils.metrics import ComprehensiveEvaluator
from src.utils.visualization import create_results_report, CausalGraphVisualizer


class ModelEvaluator:
    """Comprehensive model evaluation class."""
    
    def __init__(self, model_path: str, config_path: Optional[str] = None):
        self.model_path = Path(model_path)
        self.config_path = config_path
        
        # Load model
        self.model = self.load_model()
        self.predictor = CSMLPredictor(self.model)
        
        # Initialize evaluator
        self.evaluator = ComprehensiveEvaluator()
        self.graph_visualizer = CausalGraphVisualizer()
        
    def load_model(self) -> CSMLModel:
        """Load trained model from checkpoint."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")
        
        try:
            # Try loading as PyTorch Lightning checkpoint
            model = CSMLModel.load_from_checkpoint(str(self.model_path))
            print(f"✅ Loaded PyTorch Lightning model from {self.model_path}")
        except Exception as e:
            try:
                # Try loading as regular PyTorch checkpoint
                checkpoint = torch.load(self.model_path, map_location='cpu')
                
                # Initialize model with saved hyperparameters
                if 'hyperparameters' in checkpoint:
                    model = CSMLModel(**checkpoint['hyperparameters'])
                else:
                    # Use default parameters
                    model = CSMLModel()
                
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ Loaded PyTorch model from {self.model_path}")
                
            except Exception as e2:
                raise ValueError(f"Failed to load model: {e}, {e2}")
        
        model.eval()
        return model
    
    def evaluate_on_dataset(self, data_dir: str, split: str = 'test') -> Dict[str, Any]:
        """Evaluate model on dataset."""
        print(f"\n📊 Evaluating on {split} set from {data_dir}")
        
        # Create data loader
        dataloaders = create_dataloaders(
            data_dir=data_dir,
            batch_size=32,
            meta_learning=False
        )
        
        if split not in dataloaders:
            raise ValueError(f"Split '{split}' not found in data")
        
        dataloader = dataloaders[split]
        
        # Collect predictions and ground truth
        all_predictions = []
        all_targets = []
        all_task_types = []
        all_inputs = []
        
        device = next(self.model.parameters()).device
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if batch_idx % 10 == 0:
                    print(f"Processing batch {batch_idx}/{len(dataloader)}")
                
                inputs = batch['inputs'].to(device)
                targets = batch['targets'].to(device)
                
                # Get predictions
                predictions = self.model(inputs)
                
                # Store results
                all_predictions.extend(predictions.cpu().numpy().flatten())
                all_targets.extend(targets.cpu().numpy().flatten())
                all_inputs.append(inputs.cpu())
                
                # Get task types if available
                if 'metadata' in batch:
                    task_types = [meta.get('task_type', 'unknown') for meta in batch['metadata']]
                    all_task_types.extend(task_types)
                else:
                    all_task_types.extend(['unknown'] * len(predictions))
        
        # Compute metrics
        results = self.compute_metrics(all_predictions, all_targets, all_task_types)
        
        # Add model-specific metrics
        results['causal_graph'] = self.predictor.get_causal_graph()
        results['num_samples'] = len(all_predictions)
        
        return results
    
    def compute_metrics(
        self, 
        predictions: List[float], 
        targets: List[float], 
        task_types: List[str]
    ) -> Dict[str, Any]:
        """Compute comprehensive evaluation metrics."""
        
        predictions = np.array(predictions)
        targets = np.array(targets)
        
        # Overall metrics
        mse = np.mean((predictions - targets) ** 2)
        mae = np.mean(np.abs(predictions - targets))
        rmse = np.sqrt(mse)
        
        # Correlation
        correlation = np.corrcoef(predictions, targets)[0, 1] if len(predictions) > 1 else 0.0
        
        # R-squared
        ss_res = np.sum((targets - predictions) ** 2)
        ss_tot = np.sum((targets - np.mean(targets)) ** 2)
        r_squared = 1 - (ss_res / (ss_tot + 1e-8))
        
        overall_metrics = {
            'mse': float(mse),
            'mae': float(mae),
            'rmse': float(rmse),
            'correlation': float(correlation),
            'r_squared': float(r_squared)
        }
        
        # Per-task-type metrics
        task_type_metrics = {}
        unique_task_types = list(set(task_types))
        
        for task_type in unique_task_types:
            mask = np.array(task_types) == task_type
            if np.sum(mask) > 0:
                task_predictions = predictions[mask]
                task_targets = targets[mask]
                
                task_mse = np.mean((task_predictions - task_targets) ** 2)
                task_mae = np.mean(np.abs(task_predictions - task_targets))
                task_corr = np.corrcoef(task_predictions, task_targets)[0, 1] if len(task_predictions) > 1 else 0.0
                
                task_type_metrics[task_type] = {
                    'mse': float(task_mse),
                    'mae': float(task_mae),
                    'correlation': float(task_corr),
                    'num_samples': int(np.sum(mask))
                }
        
        return {
            'overall': overall_metrics,
            'by_task_type': task_type_metrics,
            'predictions': predictions.tolist(),
            'targets': targets.tolist(),
            'task_types': task_types
        }
    
    def analyze_causal_graph(self, save_path: Optional[str] = None) -> Dict[str, Any]:
        """Analyze the learned causal graph."""
        causal_graph = self.predictor.get_causal_graph()
        
        # Basic statistics
        num_edges = np.sum(np.abs(causal_graph) > 0.1)
        total_possible_edges = causal_graph.shape[0] * (causal_graph.shape[1] - 1)  # Exclude diagonal
        sparsity = 1.0 - (num_edges / total_possible_edges)
        
        # Strongest connections
        abs_graph = np.abs(causal_graph)
        np.fill_diagonal(abs_graph, 0)  # Remove self-connections
        
        # Find top edges
        flat_indices = np.argsort(abs_graph.flatten())[-10:]  # Top 10 edges
        top_edges = []
        for idx in reversed(flat_indices):
            i, j = np.unravel_index(idx, abs_graph.shape)
            if abs_graph[i, j] > 0.1:  # Only include significant edges
                top_edges.append({
                    'from': int(i),
                    'to': int(j),
                    'weight': float(causal_graph[i, j])
                })
        
        analysis = {
            'num_nodes': int(causal_graph.shape[0]),
            'num_edges': int(num_edges),
            'sparsity': float(sparsity),
            'max_weight': float(np.max(np.abs(causal_graph))),
            'mean_weight': float(np.mean(np.abs(causal_graph[abs_graph > 0.1]))),
            'top_edges': top_edges
        }
        
        # Visualize if save path provided
        if save_path:
            self.graph_visualizer.plot_graph_network(
                causal_graph,
                save_path=save_path
            )
        
        return analysis
    
    def test_intervention_prediction(
        self, 
        test_inputs: torch.Tensor,
        interventions: Dict[int, float]
    ) -> Dict[str, Any]:
        """Test intervention prediction capabilities."""
        device = next(self.model.parameters()).device
        test_inputs = test_inputs.to(device)
        
        # Get baseline predictions
        baseline_predictions = self.predictor.predict(test_inputs)
        
        # Get intervention predictions
        intervention_predictions = self.predictor.predict_with_intervention(
            test_inputs, interventions
        )
        
        # Compute differences
        differences = intervention_predictions - baseline_predictions
        
        return {
            'baseline_predictions': baseline_predictions.cpu().numpy().tolist(),
            'intervention_predictions': intervention_predictions.cpu().numpy().tolist(),
            'differences': differences.cpu().numpy().tolist(),
            'interventions': interventions
        }


@hydra.main(version_base=None, config_path="../../configs", config_name="eval_config")
def main(cfg: DictConfig) -> None:
    """Main evaluation function."""
    
    print("=" * 60)
    print("CSML MODEL EVALUATION")
    print("=" * 60)
    
    # Initialize evaluator
    evaluator = ModelEvaluator(
        model_path=cfg.model.checkpoint_path,
        config_path=cfg.model.get('config_path')
    )
    
    # Create output directory
    output_dir = Path(cfg.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results = {}
    
    # Evaluate on dataset
    if cfg.evaluation.evaluate_dataset:
        print("\n🔍 Evaluating on dataset...")
        dataset_results = evaluator.evaluate_on_dataset(
            data_dir=cfg.paths.data_dir,
            split=cfg.evaluation.split
        )
        results['dataset_evaluation'] = dataset_results
        
        print(f"✅ Dataset evaluation completed")
        print(f"📊 Overall MSE: {dataset_results['overall']['mse']:.4f}")
        print(f"📊 Overall Correlation: {dataset_results['overall']['correlation']:.4f}")
    
    # Analyze causal graph
    if cfg.evaluation.analyze_causal_graph:
        print("\n🔗 Analyzing causal graph...")
        graph_save_path = output_dir / "causal_graph.png"
        graph_analysis = evaluator.analyze_causal_graph(save_path=str(graph_save_path))
        results['causal_graph_analysis'] = graph_analysis
        
        print(f"✅ Causal graph analysis completed")
        print(f"🔗 Number of edges: {graph_analysis['num_edges']}")
        print(f"🔗 Sparsity: {graph_analysis['sparsity']:.3f}")
    
    # Test interventions
    if cfg.evaluation.test_interventions:
        print("\n🧪 Testing intervention predictions...")
        # Create dummy test inputs
        test_inputs = torch.randn(10, 3, 224, 224)
        interventions = {0: 1.0, 2: -0.5}  # Example interventions
        
        intervention_results = evaluator.test_intervention_prediction(
            test_inputs, interventions
        )
        results['intervention_testing'] = intervention_results
        
        print("✅ Intervention testing completed")
    
    # Save results
    results_path = output_dir / "evaluation_results.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Create comprehensive report
    if cfg.evaluation.create_report:
        create_results_report(
            results,
            output_dir / "report",
            model_name="CSML"
        )
    
    print(f"\n🎉 Evaluation completed successfully!")
    print(f"📁 Results saved in: {output_dir}")


def evaluate_model_simple(model_path: str, data_dir: str, output_dir: str = "evaluation_results"):
    """Simple evaluation function for programmatic use."""
    
    evaluator = ModelEvaluator(model_path)
    
    # Evaluate on test set
    results = evaluator.evaluate_on_dataset(data_dir, split='test')
    
    # Analyze causal graph
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    graph_analysis = evaluator.analyze_causal_graph(
        save_path=str(output_path / "causal_graph.png")
    )
    
    # Combine results
    full_results = {
        'evaluation': results,
        'causal_analysis': graph_analysis
    }
    
    # Save results
    with open(output_path / "results.json", 'w') as f:
        json.dump(full_results, f, indent=2, default=str)
    
    return full_results


if __name__ == "__main__":
    # Handle command line arguments
    parser = argparse.ArgumentParser(description='Evaluate CSML model')
    parser.add_argument('--model_path', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to data directory')
    parser.add_argument('--output_dir', type=str, default='evaluation_results', help='Output directory')
    parser.add_argument('--use_hydra', action='store_true', help='Use Hydra configuration')
    
    args = parser.parse_args()
    
    if args.use_hydra:
        main()
    else:
        results = evaluate_model_simple(args.model_path, args.data_dir, args.output_dir)
        print("Evaluation completed. Results:")
        print(json.dumps(results['evaluation']['overall'], indent=2))


# Export classes and functions
__all__ = ['ModelEvaluator', 'evaluate_model_simple', 'main']