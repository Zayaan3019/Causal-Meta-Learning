#!/usr/bin/env python3
"""
Script to run multiple CSML experiments.
"""

import subprocess
import sys
from pathlib import Path
import argparse
import yaml
from typing import List, Dict, Any

project_root = Path(__file__).parent.parent


def run_experiment(experiment_name: str, config_overrides: Dict[str, Any] = None) -> int:
    """Run a single experiment."""
    
    cmd = [
        sys.executable, "-m", "src.training.train",
        f"experiment={experiment_name}"
    ]
    
    # Add config overrides
    if config_overrides:
        for key, value in config_overrides.items():
            cmd.append(f"{key}={value}")
    
    print(f"🚀 Running experiment: {experiment_name}")
    print(f"💻 Command: {' '.join(cmd)}")
    
    # Run experiment
    result = subprocess.run(cmd, cwd=project_root)
    
    if result.returncode == 0:
        print(f"✅ Experiment {experiment_name} completed successfully")
    else:
        print(f"❌ Experiment {experiment_name} failed with code {result.returncode}")
    
    return result.returncode


def run_ablation_study() -> List[int]:
    """Run complete ablation study."""
    
    experiments = [
        ("causal_world_5shot", {"model.name": "csml"}),
        ("causal_world_5shot", {"model.name": "baseline"}),
        ("causal_world_5shot", {"model.params.causal_lambda": 0.0}),  # No causal regularization
        ("causal_world_5shot", {"model.params.num_symbols": 4}),       # Fewer symbols
        ("causal_world_5shot", {"model.params.hidden_dim": 128}),      # Smaller hidden dim
    ]
    
    results = []
    
    for experiment, overrides in experiments:
        result_code = run_experiment(experiment, overrides)
        results.append(result_code)
    
    return results


def run_hyperparameter_sweep() -> List[int]:
    """Run hyperparameter sweep."""
    
    # Different hyperparameter combinations
    hyperparams = [
        {"model.params.learning_rate": 0.001, "model.params.causal_lambda": 0.01},
        {"model.params.learning_rate": 0.001, "model.params.causal_lambda": 0.05},
        {"model.params.learning_rate": 0.005, "model.params.causal_lambda": 0.01},
        {"model.params.learning_rate": 0.005, "model.params.causal_lambda": 0.05},
    ]
    
    results = []
    
    for i, params in enumerate(hyperparams):
        print(f"\n🔬 Hyperparameter sweep {i+1}/{len(hyperparams)}")
        result_code = run_experiment("causal_world_5shot", params)
        results.append(result_code)
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Run CSML experiments')
    parser.add_argument('--experiment', type=str, default='causal_world_5shot',
                       help='Experiment name to run')
    parser.add_argument('--ablation', action='store_true',
                       help='Run ablation study')
    parser.add_argument('--sweep', action='store_true', 
                       help='Run hyperparameter sweep')
    parser.add_argument('--all', action='store_true',
                       help='Run all predefined experiments')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("CSML EXPERIMENT RUNNER")
    print("=" * 60)
    
    if args.ablation:
        print("🔬 Running ablation study...")
        results = run_ablation_study()
        success_rate = sum(1 for r in results if r == 0) / len(results)
        print(f"📊 Ablation study completed. Success rate: {success_rate:.2%}")
        
    elif args.sweep:
        print("🎯 Running hyperparameter sweep...")
        results = run_hyperparameter_sweep()
        success_rate = sum(1 for r in results if r == 0) / len(results)
        print(f"📊 Hyperparameter sweep completed. Success rate: {success_rate:.2%}")
        
    elif args.all:
        print("🚀 Running all experiments...")
        
        experiments = [
            "causal_world_5shot",
            "intervention_study", 
            "ablation"
        ]
        
        results = []
        for exp in experiments:
            result_code = run_experiment(exp)
            results.append(result_code)
        
        success_rate = sum(1 for r in results if r == 0) / len(results)
        print(f"📊 All experiments completed. Success rate: {success_rate:.2%}")
        
    else:
        # Run single experiment
        result_code = run_experiment(args.experiment)
        
        if result_code == 0:
            print("🎉 Experiment completed successfully!")
        else:
            print("💥 Experiment failed!")
            sys.exit(result_code)


if __name__ == "__main__":
    main()
