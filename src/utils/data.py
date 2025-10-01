"""
Data loading and preprocessing utilities for CSML.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
import os
from PIL import Image
import cv2
from typing import Dict, List, Tuple, Optional, Any, Union
import random
from pathlib import Path
import h5py


class CausalWorldDataset(Dataset):
    """
    Dataset class for CausalWorld tasks.
    """
    
    def __init__(
        self,
        data_dir: str,
        task_types: Optional[List[str]] = None,
        image_size: Tuple[int, int] = (224, 224),
        normalize: bool = True,
        augment: bool = False
    ):
        self.data_dir = Path(data_dir)
        self.task_types = task_types or ['prediction', 'intervention', 'counterfactual']
        self.image_size = image_size
        self.normalize = normalize
        self.augment = augment
        
        # Load task metadata
        tasks_file = self.data_dir / 'tasks.json'
        if tasks_file.exists():
            with open(tasks_file, 'r') as f:
                self.tasks = json.load(f)
        else:
            raise FileNotFoundError(f"Tasks file not found: {tasks_file}")
        
        # Filter by task types
        if task_types:
            self.tasks = [t for t in self.tasks if t['task_type'] in task_types]
        
        print(f"Loaded {len(self.tasks)} tasks from {data_dir}")
        
        # Compute normalization statistics
        if self.normalize:
            self.mean = torch.tensor([0.485, 0.456, 0.406])
            self.std = torch.tensor([0.229, 0.224, 0.225])
    
    def __len__(self) -> int:
        return len(self.tasks)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        task = self.tasks[idx]
        
        # Load image
        image_path = self.data_dir / task['image_path']
        if image_path.exists():
            image = self.load_image(image_path)
        else:
            # Create dummy image if not found
            image = torch.randn(3, *self.image_size)
        
        # Prepare target
        target = torch.tensor([task['answer']], dtype=torch.float32)
        
        # Create sample
        sample = {
            'input': image,
            'target': target,
            'task_type': task['task_type'],
            'question': task['question'],
            'task_id': task['id'],
            'initial_state': task['initial_state']
        }
        
        if task.get('intervention'):
            sample['intervention'] = task['intervention']
        
        return sample
    
    def load_image(self, image_path: Path) -> torch.Tensor:
        """Load and preprocess image."""
        try:
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                # Try PIL as fallback
                image = np.array(Image.open(image_path))
            
            # Convert BGR to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize
            image = cv2.resize(image, self.image_size)
            
            # Convert to tensor and normalize
            image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
            
            # Apply normalization
            if self.normalize:
                image = (image - self.mean.view(3, 1, 1)) / self.std.view(3, 1, 1)
            
            # Data augmentation
            if self.augment and random.random() > 0.5:
                image = self.apply_augmentation(image)
            
            return image
            
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return dummy image
            if self.normalize:
                return torch.randn(3, *self.image_size)
            else:
                return torch.rand(3, *self.image_size)
    
    def apply_augmentation(self, image: torch.Tensor) -> torch.Tensor:
        """Apply simple data augmentation."""
        # Random horizontal flip
        if random.random() > 0.5:
            image = torch.flip(image, dims=[2])
        
        # Random brightness adjustment
        if random.random() > 0.5:
            brightness_factor = 0.8 + random.random() * 0.4  # 0.8 to 1.2
            image = image * brightness_factor
            image = torch.clamp(image, 0, 1)
        
        return image


class MetaLearningDataset(Dataset):
    """
    Dataset for meta-learning with support and query sets.
    """
    
    def __init__(
        self,
        base_dataset: CausalWorldDataset,
        n_way: int = 3,  # Number of task types per episode
        k_shot: int = 5,  # Number of support examples per task type
        q_query: int = 10,  # Number of query examples per task type
        num_episodes: int = 1000
    ):
        self.base_dataset = base_dataset
        self.n_way = n_way
        self.k_shot = k_shot
        self.q_query = q_query
        self.num_episodes = num_episodes
        
        # Group tasks by type
        self.tasks_by_type = {}
        for i, task in enumerate(base_dataset.tasks):
            task_type = task['task_type']
            if task_type not in self.tasks_by_type:
                self.tasks_by_type[task_type] = []
            self.tasks_by_type[task_type].append(i)
        
        self.available_task_types = list(self.tasks_by_type.keys())
        print(f"Available task types: {self.available_task_types}")
        print(f"Tasks per type: {[(t, len(indices)) for t, indices in self.tasks_by_type.items()]}")
    
    def __len__(self) -> int:
        return self.num_episodes
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        # Sample task types for this episode
        episode_task_types = random.sample(
            self.available_task_types, 
            min(self.n_way, len(self.available_task_types))
        )
        
        support_inputs = []
        support_targets = []
        query_inputs = []
        query_targets = []
        
        for task_type in episode_task_types:
            # Get available tasks for this type
            available_tasks = self.tasks_by_type[task_type]
            
            # Sample support and query tasks
            total_needed = self.k_shot + self.q_query
            if len(available_tasks) >= total_needed:
                sampled_tasks = random.sample(available_tasks, total_needed)
                support_tasks = sampled_tasks[:self.k_shot]
                query_tasks = sampled_tasks[self.k_shot:]
            else:
                # Handle case where not enough tasks available
                support_tasks = random.choices(available_tasks, k=self.k_shot)
                query_tasks = random.choices(available_tasks, k=self.q_query)
            
            # Collect support examples
            task_support_inputs = []
            task_support_targets = []
            for task_idx in support_tasks:
                sample = self.base_dataset[task_idx]
                task_support_inputs.append(sample['input'])
                task_support_targets.append(sample['target'])
            
            # Collect query examples
            task_query_inputs = []
            task_query_targets = []
            for task_idx in query_tasks:
                sample = self.base_dataset[task_idx]
                task_query_inputs.append(sample['input'])
                task_query_targets.append(sample['target'])
            
            support_inputs.append(torch.stack(task_support_inputs))
            support_targets.append(torch.stack(task_support_targets))
            query_inputs.append(torch.stack(task_query_inputs))
            query_targets.append(torch.stack(task_query_targets))
        
        return {
            'support_inputs': torch.stack(support_inputs),  # [n_way, k_shot, 3, H, W]
            'support_targets': torch.stack(support_targets),  # [n_way, k_shot, 1]
            'query_inputs': torch.stack(query_inputs),  # [n_way, q_query, 3, H, W]
            'query_targets': torch.stack(query_targets),  # [n_way, q_query, 1]
            'episode_task_types': episode_task_types
        }


class SimpleDataLoader:
    """Simple data loader for basic training."""
    
    def __init__(self, dataset: CausalWorldDataset, batch_size: int = 32, shuffle: bool = True):
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        
    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)
        
        for i in range(0, len(indices), self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            
            batch_inputs = []
            batch_targets = []
            batch_metadata = []
            
            for idx in batch_indices:
                sample = self.dataset[idx]
                batch_inputs.append(sample['input'])
                batch_targets.append(sample['target'])
                batch_metadata.append({
                    'task_type': sample['task_type'],
                    'question': sample['question'],
                    'task_id': sample['task_id']
                })
            
            yield {
                'inputs': torch.stack(batch_inputs),
                'targets': torch.stack(batch_targets),
                'metadata': batch_metadata
            }


def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    meta_learning: bool = True,
    **kwargs
) -> Dict[str, DataLoader]:
    """Create data loaders for training, validation, and testing."""
    
    dataloaders = {}
    
    for split in ['train', 'val', 'test']:
        split_dir = os.path.join(data_dir, split)
        
        if not os.path.exists(split_dir):
            print(f"Warning: {split_dir} does not exist, skipping")
            continue
        
        try:
            # Create base dataset
            base_dataset = CausalWorldDataset(
                split_dir,
                augment=(split == 'train'),
                **kwargs
            )
            
            if meta_learning and split in ['train', 'val']:
                # Create meta-learning dataset
                meta_dataset = MetaLearningDataset(base_dataset)
                dataloader = DataLoader(
                    meta_dataset,
                    batch_size=1,  # Each episode is already a "batch"
                    shuffle=(split == 'train'),
                    num_workers=num_workers,
                    pin_memory=True
                )
            else:
                # Create regular dataloader
                dataloader = DataLoader(
                    base_dataset,
                    batch_size=batch_size,
                    shuffle=(split == 'train'),
                    num_workers=num_workers,
                    pin_memory=True
                )
            
            dataloaders[split] = dataloader
            print(f"Created {split} dataloader with {len(base_dataset)} samples")
            
        except Exception as e:
            print(f"Error creating {split} dataloader: {e}")
    
    return dataloaders


class DataProcessor:
    """Utility class for data processing operations."""
    
    @staticmethod
    def normalize_targets(targets: torch.Tensor, method: str = 'standardize') -> Tuple[torch.Tensor, Dict]:
        """Normalize target values."""
        if method == 'standardize':
            mean = targets.mean()
            std = targets.std() + 1e-8
            normalized = (targets - mean) / std
            stats = {'mean': mean.item(), 'std': std.item(), 'method': method}
        elif method == 'minmax':
            min_val = targets.min()
            max_val = targets.max()
            range_val = max_val - min_val + 1e-8
            normalized = (targets - min_val) / range_val
            stats = {'min': min_val.item(), 'max': max_val.item(), 'method': method}
        else:
            normalized = targets
            stats = {'method': 'none'}
        
        return normalized, stats
    
    @staticmethod
    def denormalize_targets(normalized_targets: torch.Tensor, stats: Dict) -> torch.Tensor:
        """Denormalize target values."""
        if stats['method'] == 'standardize':
            return normalized_targets * stats['std'] + stats['mean']
        elif stats['method'] == 'minmax':
            return normalized_targets * (stats['max'] - stats['min']) + stats['min']
        else:
            return normalized_targets
    
    @staticmethod
    def create_task_balanced_batch(dataset: CausalWorldDataset, batch_size: int) -> Dict[str, torch.Tensor]:
        """Create a batch with balanced task types."""
        task_types = list(set(task['task_type'] for task in dataset.tasks))
        samples_per_type = batch_size // len(task_types)
        
        batch_inputs = []
        batch_targets = []
        batch_types = []
        
        for task_type in task_types:
            # Get tasks of this type
            type_tasks = [i for i, task in enumerate(dataset.tasks) if task['task_type'] == task_type]
            
            # Sample tasks
            sampled_indices = random.sample(type_tasks, min(samples_per_type, len(type_tasks)))
            
            for idx in sampled_indices:
                sample = dataset[idx]
                batch_inputs.append(sample['input'])
                batch_targets.append(sample['target'])
                batch_types.append(task_type)
        
        return {
            'inputs': torch.stack(batch_inputs),
            'targets': torch.stack(batch_targets),
            'task_types': batch_types
        }


def save_dataset_statistics(dataset: CausalWorldDataset, output_path: str):
    """Save dataset statistics for analysis."""
    stats = {
        'total_samples': len(dataset),
        'task_type_distribution': {},
        'target_statistics': {},
        'image_statistics': {}
    }
    
    # Collect statistics
    targets = []
    task_types = []
    
    for i in range(len(dataset)):
        sample = dataset[i]
        targets.append(sample['target'].item())
        task_types.append(sample['task_type'])
    
    # Task type distribution
    for task_type in set(task_types):
        stats['task_type_distribution'][task_type] = task_types.count(task_type)
    
    # Target statistics
    targets_tensor = torch.tensor(targets)
    stats['target_statistics'] = {
        'mean': targets_tensor.mean().item(),
        'std': targets_tensor.std().item(),
        'min': targets_tensor.min().item(),
        'max': targets_tensor.max().item()
    }
    
    # Save to file
    with open(output_path, 'w') as f:
        json.dump(stats, f, indent=2)
    
    print(f"Dataset statistics saved to {output_path}")


# Export classes and functions
__all__ = [
    'CausalWorldDataset',
    'MetaLearningDataset', 
    'SimpleDataLoader',
    'create_dataloaders',
    'DataProcessor',
    'save_dataset_statistics'
]
