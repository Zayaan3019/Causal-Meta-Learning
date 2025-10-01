"""
Meta-learning trainer for CSML models.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from typing import Dict, List, Optional, Any, Tuple
import numpy as np
import copy
from pathlib import Path
import json

from ..models.csml_model import CSMLModel, BaselineModel
from ..utils.metrics import ComprehensiveEvaluator
from ..utils.data import create_dataloaders


class MetaTrainer:
    """
    Meta-learning trainer for CSML models.
    
    Args:
        model: CSML model to train
        train_dataloader: Training data loader
        val_dataloader: Validation data loader
        test_dataloader: Test data loader (optional)
        max_epochs: Maximum number of training epochs
        patience: Early stopping patience
        save_dir: Directory to save checkpoints and logs
    """
    
    def __init__(
        self,
        model: CSMLModel,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        test_dataloader: Optional[DataLoader] = None,
        max_epochs: int = 100,
        patience: int = 15,
        save_dir: str = "experiments/checkpoints",
        log_dir: str = "experiments/logs",
        use_wandb: bool = False,
        wandb_project: str = "csml",
        **kwargs
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader
        self.max_epochs = max_epochs
        self.patience = patience
        self.save_dir = Path(save_dir)
        self.log_dir = Path(log_dir)
        self.use_wandb = use_wandb
        
        # Create directories
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize evaluator
        self.evaluator = ComprehensiveEvaluator()
        
        # Setup logging
        loggers = [TensorBoardLogger(self.log_dir, name="csml")]
        if use_wandb:
            try:
                wandb_logger = WandbLogger(project=wandb_project, name="csml_experiment")
                loggers.append(wandb_logger)
            except Exception as e:
                print(f"Failed to initialize Wandb logger: {e}")
        
        self.loggers = loggers
        
        # Setup callbacks
        self.callbacks = self._setup_callbacks()
        
        # Initialize trainer
        self.trainer = pl.Trainer(
            max_epochs=max_epochs,
            callbacks=self.callbacks,
            logger=loggers,
            accelerator="auto",
            devices="auto",
            precision=16,
            gradient_clip_val=1.0,
            deterministic=True,
            **kwargs
        )
        
        # Training history
        self.training_history = {
            'train_loss': [],
            'val_loss': [],
            'causal_graph_sparsity': [],
            'learning_rate': []
        }
    
    def _setup_callbacks(self) -> List[pl.Callback]:
        """Setup PyTorch Lightning callbacks."""
        callbacks = []
        
        # Model checkpoint callback
        checkpoint_callback = ModelCheckpoint(
            dirpath=self.save_dir,
            filename='csml-{epoch:02d}-{val_loss:.4f}',
            monitor='val_loss',
            mode='min',
            save_top_k=3,
            save_last=True,
            verbose=True
        )
        callbacks.append(checkpoint_callback)
        
        # Early stopping callback
        early_stop_callback = EarlyStopping(
            monitor='val_loss',
            patience=self.patience,
            mode='min',
            verbose=True
        )
        callbacks.append(early_stop_callback)
        
        # Learning rate monitor
        lr_monitor = LearningRateMonitor(logging_interval='epoch')
        callbacks.append(lr_monitor)
        
        # Custom callback for additional metrics
        custom_callback = CSMLTrainingCallback()
        callbacks.append(custom_callback)
        
        return callbacks
    
    def train(self) -> Dict[str, Any]:
        """Train the CSML model."""
        print("Starting CSML training...")
        
        # Fit model
        self.trainer.fit(
            self.model,
            train_dataloaders=self.train_dataloader,
            val_dataloaders=self.val_dataloader
        )
        
        # Load best model
        best_model_path = self.trainer.checkpoint_callback.best_model_path
        if best_model_path:
            print(f"Loading best model from {best_model_path}")
            self.model = CSMLModel.load_from_checkpoint(best_model_path)
        
        # Evaluate on test set if available
        test_results = {}
        if self.test_dataloader:
            print("Evaluating on test set...")
            test_results = self.evaluate()
        
        # Collect training results
        training_results = {
            'best_val_loss': self.trainer.checkpoint_callback.best_model_score.item(),
            'total_epochs': self.trainer.current_epoch,
            'training_history': self.training_history,
            'test_results': test_results
        }
        
        # Save training results
        results_path = self.save_dir / 'training_results.json'
        with open(results_path, 'w') as f:
            json.dump(training_results, f, indent=2, default=str)
        
        print(f"Training completed. Best validation loss: {training_results['best_val_loss']:.4f}")
        
        return training_results
    
    def evaluate(self) -> Dict[str, Any]:
        """Evaluate the trained model."""
        if not self.test_dataloader:
            print("No test dataloader provided for evaluation")
            return {}
        
        self.model.eval()
        test_tasks = []
        
        # Convert test data to format expected by evaluator
        with torch.no_grad():
            for batch in self.test_dataloader:
                if 'inputs' in batch and 'targets' in batch:
                    # Regular batch format
                    inputs = batch['inputs']
                    targets = batch['targets']
                    
                    for i in range(inputs.shape[0]):
                        task = {
                            'support': {
                                'inputs': inputs[i:i+1]
                            },
                            'query': {
                                'inputs': inputs[i:i+1]
                            },
                            'targets': targets[i:i+1],
                            'type': batch.get('metadata', [{}])[i].get('task_type', 'prediction'),
                            'true_graph': np.eye(self.model.hparams.num_symbols)  # Placeholder
                        }
                        test_tasks.append(task)
                else:
                    # Meta-learning batch format
                    support_inputs = batch.get('support_inputs')
                    query_inputs = batch.get('query_inputs')
                    query_targets = batch.get('query_targets')
                    
                    if support_inputs is not None and query_inputs is not None:
                        batch_size, num_tasks = support_inputs.shape[:2]
                        
                        for i in range(batch_size):
                            for j in range(num_tasks):
                                task = {
                                    'support': {
                                        'inputs': support_inputs[i, j]
                                    },
                                    'query': {
                                        'inputs': query_inputs[i, j]
                                    },
                                    'targets': query_targets[i, j] if query_targets is not None else torch.zeros(1),
                                    'type': 'prediction',
                                    'true_graph': np.eye(self.model.hparams.num_symbols)
                                }
                                test_tasks.append(task)
        
        # Evaluate using comprehensive evaluator
        if test_tasks:
            results = self.evaluator.evaluate_full_model(
                self.model,
                test_tasks[:100],  # Limit for memory
                device=next(self.model.parameters()).device
            )
        else:
            results = {'error': 'No valid test tasks found'}
        
        return results
    
    def save_model(self, filepath: str):
        """Save the trained model."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'hyperparameters': self.model.hparams,
            'training_history': self.training_history
        }, filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load a trained model."""
        checkpoint = torch.load(filepath, map_location='cpu')
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.training_history = checkpoint.get('training_history', {})
        print(f"Model loaded from {filepath}")


class CSMLTrainingCallback(pl.Callback):
    """Custom callback for CSML-specific metrics and logging."""
    
    def on_train_epoch_end(self, trainer, pl_module):
        """Called at the end of each training epoch."""
        # Log causal graph sparsity
        if hasattr(pl_module, 'causal_graph'):
            sparsity = torch.mean(torch.abs(pl_module.causal_graph))
            trainer.logger.log_metrics({'causal_graph_sparsity': sparsity}, step=trainer.current_epoch)
    
    def on_validation_epoch_end(self, trainer, pl_module):
        """Called at the end of each validation epoch."""
        # Additional validation metrics
        current_lr = trainer.optimizers[0].param_groups[0]['lr']
        trainer.logger.log_metrics({'learning_rate': current_lr}, step=trainer.current_epoch)


class BaselineTrainer:
    """Simple trainer for baseline models."""
    
    def __init__(
        self,
        model: BaselineModel,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        max_epochs: int = 100,
        save_dir: str = "experiments/checkpoints/baseline",
        **kwargs
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.val_dataloader = val_dataloader
        self.save_dir = Path(save_dir)
        
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup callbacks
        callbacks = [
            ModelCheckpoint(
                dirpath=self.save_dir,
                filename='baseline-{epoch:02d}-{val_loss:.4f}',
                monitor='val_loss',
                mode='min',
                save_top_k=1
            ),
            EarlyStopping(monitor='val_loss', patience=15, mode='min')
        ]
        
        # Initialize trainer
        self.trainer = pl.Trainer(
            max_epochs=max_epochs,
            callbacks=callbacks,
            logger=TensorBoardLogger(self.save_dir.parent / "logs", name="baseline"),
            accelerator="auto",
            devices="auto",
            **kwargs
        )
    
    def train(self) -> Dict[str, Any]:
        """Train the baseline model."""
        print("Training baseline model...")
        
        self.trainer.fit(
            self.model,
            train_dataloaders=self.train_dataloader,
            val_dataloaders=self.val_dataloader
        )
        
        results = {
            'best_val_loss': self.trainer.checkpoint_callback.best_model_score.item(),
            'total_epochs': self.trainer.current_epoch
        }
        
        print(f"Baseline training completed. Best validation loss: {results['best_val_loss']:.4f}")
        
        return results


def create_trainer_from_config(config: Dict[str, Any]) -> MetaTrainer:
    """Create trainer from configuration dictionary."""
    
    # Initialize model
    model = CSMLModel(**config.get('model', {}))
    
    # Create data loaders
    dataloaders = create_dataloaders(
        data_dir=config.get('data_dir', 'data'),
        **config.get('data', {})
    )
    
    # Initialize trainer
    trainer = MetaTrainer(
        model=model,
        train_dataloader=dataloaders['train'],
        val_dataloader=dataloaders['val'],
        test_dataloader=dataloaders.get('test'),
        **config.get('trainer', {})
    )
    
    return trainer


def run_ablation_study(
    base_config: Dict[str, Any],
    ablations: Dict[str, Dict[str, Any]],
    data_dir: str
) -> Dict[str, Dict[str, float]]:
    """Run ablation study with different model configurations."""
    
    results = {}
    
    # Create base data loaders
    dataloaders = create_dataloaders(data_dir)
    
    for ablation_name, ablation_config in ablations.items():
        print(f"\nRunning ablation: {ablation_name}")
        
        # Merge configs
        config = base_config.copy()
        config.update(ablation_config)
        
        # Create model
        if ablation_name == 'baseline':
            model = BaselineModel(**config.get('model', {}))
            trainer = BaselineTrainer(
                model=model,
                train_dataloader=dataloaders['train'],
                val_dataloader=dataloaders['val'],
                max_epochs=config.get('max_epochs', 50)
            )
        else:
            model = CSMLModel(**config.get('model', {}))
            trainer = MetaTrainer(
                model=model,
                train_dataloader=dataloaders['train'],
                val_dataloader=dataloaders['val'],
                test_dataloader=dataloaders.get('test'),
                max_epochs=config.get('max_epochs', 50),
                save_dir=f"experiments/ablations/{ablation_name}"
            )
        
        # Train model
        training_results = trainer.train()
        
        # Evaluate if test data available
        if hasattr(trainer, 'evaluate') and dataloaders.get('test'):
            eval_results = trainer.evaluate()
            results[ablation_name] = {
                'val_loss': training_results['best_val_loss'],
                **eval_results.get('overall', {})
            }
        else:
            results[ablation_name] = {
                'val_loss': training_results['best_val_loss']
            }
    
    return results


# Export classes and functions
__all__ = [
    'MetaTrainer',
    'CSMLTrainingCallback',
    'BaselineTrainer',
    'create_trainer_from_config',
    'run_ablation_study'
]
