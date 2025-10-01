# Causal-Symbolic Meta-Learning (CSML)

**Inducing Causal World Models for Few-Shot Generalization**

## Overview

CSML introduces a novel meta-learning framework that learns causal world models for robust few-shot generalization. Unlike traditional approaches that rely on spurious correlations, CSML discovers and exploits underlying causal structures to achieve human-like sample efficiency.

### Key Features
- **Differentiable Causal Discovery**: NOTEARS-based causal graph learning
- **Symbolic Reasoning**: Vision Transformer perception with symbolic representations
- **Graph Neural Networks**: Structured reasoning on learned causal graphs
- **Meta-Learning**: Few-shot adaptation with causal priors
- **CausalWorld**: Physics-based benchmark for causal reasoning

## Architecture

Raw Input → Perception Module → Symbolic Variables → Causal Induction → Causal Graph → Reasoning Module → Predictions

## Clone repository
git clone https://github.com/username/csml.git
cd csml

## Install dependencies
pip install -e .

## Quick Start

from csml.models import CSMLModel
from csml.environments import CausalWorld

## Initialize model
model = CSMLModel(
num_symbols=8,
symbol_dim=64,
hidden_dim=256
)

## Create environment
env = CausalWorld(task_types=['prediction', 'intervention', 'counterfactual'])

## Train
python -m csml.training.train experiment=causal_world_5shot



## Results

| Model | Prediction | Intervention | Counterfactual |
|-------|------------|--------------|----------------|
| MAML | 81.3% | 34.5% | 33.9% |
| **CSML** | **95.4%** | **91.7%** | **90.5%** |

## Usage Examples

### Training
Default training
python -m csml.training.train

## Custom hyperparameters
python -m csml.training.train model.params.learning_rate=0.01

## Ablation study
python scripts/run_experiments.py --ablation


### Evaluation
python -m csml.evaluation.evaluate
--model_path checkpoints/best.ckpt
--data_dir data/test


### Data Generation
python scripts/generate_datasets.py
--num_train 1000
--num_val 200
--num_test 200


## Configuration

Key parameters in `configs/model/csml.yaml`:

## params:
num_symbols: 8 # Number of symbolic variables
causal_lambda: 0.01 # Causal regularization
learning_rate: 0.001 # Learning rate
hidden_dim: 256 # Reasoning module size


## Citation

@article{zayaan2025csml,
title={Causal-Symbolic Meta-Learning: Inducing Causal World Models for Few-Shot Generalization},
author={Mohamed Zayaan S},
journal={arXiv preprint arXiv:2509.12387},
year={2025}
}
