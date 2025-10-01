"""
Main training script for CSML models.
"""

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
from pathlib import Path
import sys
import os
import logging
from typing import Dict, Any

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

from src.models.csml_model import CSMLModel, BaselineModel
from src.training.trainer import MetaTrainer, BaselineTrainer
from src.utils.data import create_dataloaders
from src.utils.visualization import create_results_report

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training function."""
    
    print("=" * 60)
    print("CAUSAL-SYMBOLIC META-LEARNING (CSML) TRAINING")
    print("=" * 60)
    
    # Print configuration
    print("\nConfiguration:")
    print(OmegaConf.to_yaml(cfg))
    
    # Set random seeds for reproducibility
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    
    # Create output directory
    output_dir = Path(cfg.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        # Create data loaders
        print("\n📊 Creating data loaders...")
        dataloaders = create_dataloaders(
            data_dir=cfg.paths.data_dir,
            batch_size=cfg.data.batch_size,
            num_workers=cfg.data.num_workers,
            meta_learning=cfg.training.meta_learning,
            **cfg.data.get('params', {})
        )
        
        if not dataloaders:
            raise ValueError("No data loaders created. Check data directory and configuration.")
        
        print(f"✅ Created data loaders for: {list(dataloaders.keys())}")
        
        # Initialize model
        print(f"\n🧠 Initializing {cfg.model.name} model...")
        
        if cfg.model.name == 'csml':
            model = CSMLModel(
                **cfg.model.params,
                **cfg.model.get('csml_params', {})
            )
        elif cfg.model.name == 'baseline':
            model = BaselineModel(
                **cfg.model.params
            )
        else:
            raise ValueError(f"Unknown model: {cfg.model.name}")
        
        print(f"✅ Model initialized with {sum(p.numel() for p in model.parameters()):,} parameters")
        
        # Initialize trainer
        print(f"\n🚀 Initializing trainer...")
        
        if cfg.model.name == 'csml':
            trainer = MetaTrainer(
                model=model,
                train_dataloader=dataloaders['train'],
                val_dataloader=dataloaders['val'],
                test_dataloader=dataloaders.get('test'),
                save_dir=output_dir / "checkpoints",
                log_dir=output_dir / "logs",
                use_wandb=cfg.logging.get('use_wandb', False),
                wandb_project=cfg.logging.get('wandb_project', 'csml'),
                **cfg.training.params
            )
        else:
            trainer = BaselineTrainer(
                model=model,
                train_dataloader=dataloaders['train'],
                val_dataloader=dataloaders['val'],
                save_dir=output_dir / "checkpoints",
                **cfg.training.params
            )
        
        print("✅ Trainer initialized")
        
        # Train model
        print(f"\n🔥 Starting training for {cfg.training.params.max_epochs} epochs...")
        training_results = trainer.train()
        
        # Save final model
        model_save_path = output_dir / "final_model.pt"
        trainer.save_model(str(model_save_path))
        
        # Evaluate model
        if dataloaders.get('test') and hasattr(trainer, 'evaluate'):
            print("\n📈 Evaluating model...")
            evaluation_results = trainer.evaluate()
            
            # Create results report
            all_results = {
                'training_results': training_results,
                'evaluation_results': evaluation_results,
                'model_config': dict(cfg.model),
                'training_config': dict(cfg.training)
            }
            
            create_results_report(
                all_results,
                output_dir / "results",
                model_name=cfg.model.name.upper()
            )
            
            print("✅ Evaluation completed and results saved")
        
        print(f"\n🎉 Training completed successfully!")
        print(f"📁 Results saved in: {output_dir}")
        print(f"🏆 Best validation loss: {training_results.get('best_val_loss', 'N/A')}")
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        raise


def train_with_config(config_path: str) -> Dict[str, Any]:
    """Train model with configuration file (for programmatic use)."""
    
    # Load configuration
    with open(config_path, 'r') as f:
        cfg = OmegaConf.load(f)
    
    # Set up paths
    output_dir = Path(cfg.paths.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create data loaders
    dataloaders = create_dataloaders(
        data_dir=cfg.paths.data_dir,
        **cfg.data
    )
    
    # Initialize model
    if cfg.model.name == 'csml':
        model = CSMLModel(**cfg.model.params)
        trainer = MetaTrainer(
            model=model,
            train_dataloader=dataloaders['train'],
            val_dataloader=dataloaders['val'],
            test_dataloader=dataloaders.get('test'),
            save_dir=output_dir / "checkpoints",
            **cfg.training.params
        )
    else:
        model = BaselineModel(**cfg.model.params)
        trainer = BaselineTrainer(
            model=model,
            train_dataloader=dataloaders['train'],
            val_dataloader=dataloaders['val'],
            save_dir=output_dir / "checkpoints",
            **cfg.training.params
        )
    
    # Train
    results = trainer.train()
    
    return results


if __name__ == "__main__":
    main()
