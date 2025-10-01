#!/usr/bin/env python3
"""
Script to preprocess CausalWorld data for training.
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from tqdm import tqdm
import pickle
import h5py

project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.utils.data import CausalWorldDataset, save_dataset_statistics


def preprocess_images(data_dir: Path, target_size: tuple = (224, 224)):
    """Preprocess images to consistent format and size."""
    
    print(f"🖼️  Preprocessing images in {data_dir}")
    
    # Find all image files
    image_files = list(data_dir.glob("*.png")) + list(data_dir.glob("*.jpg"))
    
    processed_count = 0
    failed_count = 0
    
    for image_path in tqdm(image_files, desc="Processing images"):
        try:
            # Load image
            image = cv2.imread(str(image_path))
            if image is None:
                image = np.array(Image.open(image_path))
            
            # Convert BGR to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize to target size
            image = cv2.resize(image, target_size)
            
            # Save processed image
            cv2.imwrite(str(image_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            
            processed_count += 1
            
        except Exception as e:
            print(f"❌ Failed to process {image_path}: {e}")
            failed_count += 1
    
    print(f"✅ Processed {processed_count} images, {failed_count} failed")


def validate_task_data(data_dir: Path) -> bool:
    """Validate task data format and consistency."""
    
    tasks_file = data_dir / "tasks.json"
    
    if not tasks_file.exists():
        print(f"❌ tasks.json not found in {data_dir}")
        return False
    
    try:
        with open(tasks_file, 'r') as f:
            tasks = json.load(f)
        
        print(f"📊 Found {len(tasks)} tasks")
        
        # Validate task structure
        required_fields = ['id', 'task_type', 'question', 'answer', 'image_path']
        valid_count = 0
        
        for i, task in enumerate(tasks):
            # Check required fields
            missing_fields = [field for field in required_fields if field not in task]
            
            if missing_fields:
                print(f"⚠️  Task {i} missing fields: {missing_fields}")
                continue
            
            # Check if image exists
            image_path = data_dir / task['image_path']
            if not image_path.exists():
                print(f"⚠️  Task {i} image not found: {image_path}")
                continue
            
            valid_count += 1
        
        print(f"✅ {valid_count}/{len(tasks)} tasks are valid")
        
        # Check task type distribution
        task_types = [task['task_type'] for task in tasks if 'task_type' in task]
        type_counts = {t: task_types.count(t) for t in set(task_types)}
        
        print("📈 Task type distribution:")
        for task_type, count in type_counts.items():
            print(f"  {task_type}: {count}")
        
        return valid_count > 0
        
    except Exception as e:
        print(f"❌ Error validating task data: {e}")
        return False


def create_data_splits(data_dir: Path, train_ratio: float = 0.7, val_ratio: float = 0.15):
    """Create train/val/test splits from raw data."""
    
    raw_tasks_file = data_dir / "raw" / "tasks.json"
    
    if not raw_tasks_file.exists():
        print(f"❌ Raw tasks file not found: {raw_tasks_file}")
        return
    
    with open(raw_tasks_file, 'r') as f:
        all_tasks = json.load(f)
    
    # Shuffle tasks
    np.random.seed(42)
    indices = np.random.permutation(len(all_tasks))
    
    # Calculate split sizes
    n_train = int(len(all_tasks) * train_ratio)
    n_val = int(len(all_tasks) * val_ratio)
    
    # Split indices
    train_indices = indices[:n_train]
    val_indices = indices[n_train:n_train + n_val]
    test_indices = indices[n_train + n_val:]
    
    splits = {
        'train': train_indices,
        'val': val_indices, 
        'test': test_indices
    }
    
    # Create split directories and save tasks
    for split_name, split_indices in splits.items():
        split_dir = data_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        
        split_tasks = [all_tasks[i] for i in split_indices]
        
        # Save tasks
        with open(split_dir / "tasks.json", 'w') as f:
            json.dump(split_tasks, f, indent=2)
        
        print(f"📁 Created {split_name} split with {len(split_tasks)} tasks")


def compute_dataset_statistics(data_dir: Path):
    """Compute and save dataset statistics."""
    
    splits = ['train', 'val', 'test']
    
    for split in splits:
        split_dir = data_dir / split
        
        if not (split_dir / "tasks.json").exists():
            continue
        
        try:
            # Create dataset
            dataset = CausalWorldDataset(str(split_dir))
            
            # Save statistics
            stats_path = split_dir / "statistics.json"
            save_dataset_statistics(dataset, str(stats_path))
            
            print(f"📊 Computed statistics for {split} split")
            
        except Exception as e:
            print(f"❌ Failed to compute statistics for {split}: {e}")


def create_preprocessed_cache(data_dir: Path):
    """Create preprocessed data cache for faster loading."""
    
    splits = ['train', 'val', 'test']
    
    for split in splits:
        split_dir = data_dir / split
        
        if not (split_dir / "tasks.json").exists():
            continue
        
        try:
            print(f"🗄️  Creating cache for {split} split...")
            
            # Create dataset
            dataset = CausalWorldDataset(str(split_dir))
            
            # Cache data
            cached_data = []
            
            for i in tqdm(range(len(dataset)), desc=f"Caching {split}"):
                sample = dataset[i]
                cached_data.append({
                    'input': sample['input'].numpy(),
                    'target': sample['target'].numpy(),
                    'task_type': sample['task_type'],
                    'task_id': sample['task_id']
                })
            
            # Save cache
            cache_file = split_dir / "cached_data.pkl"
            with open(cache_file, 'wb') as f:
                pickle.dump(cached_data, f)
            
            print(f"✅ Created cache for {split} split: {cache_file}")
            
        except Exception as e:
            print(f"❌ Failed to create cache for {split}: {e}")


def create_hdf5_dataset(data_dir: Path):
    """Create HDF5 dataset for efficient loading."""
    
    splits = ['train', 'val', 'test']
    
    for split in splits:
        split_dir = data_dir / split
        
        if not (split_dir / "tasks.json").exists():
            continue
        
        try:
            print(f"💾 Creating HDF5 dataset for {split} split...")
            
            # Create dataset
            dataset = CausalWorldDataset(str(split_dir))
            
            # Create HDF5 file
            h5_file = split_dir / f"{split}_data.h5"
            
            with h5py.File(h5_file, 'w') as f:
                # Create datasets
                inputs_dset = f.create_dataset(
                    'inputs', 
                    (len(dataset), 3, 224, 224), 
                    dtype=np.float32,
                    compression='gzip'
                )
                
                targets_dset = f.create_dataset(
                    'targets',
                    (len(dataset), 1),
                    dtype=np.float32
                )
                
                task_types_dset = f.create_dataset(
                    'task_types',
                    (len(dataset),),
                    dtype=h5py.string_dtype(encoding='utf-8')
                )
                
                # Fill datasets
                for i in tqdm(range(len(dataset)), desc=f"Writing {split} HDF5"):
                    sample = dataset[i]
                    inputs_dset[i] = sample['input'].numpy()
                    targets_dset[i] = sample['target'].numpy()
                    task_types_dset[i] = sample['task_type']
            
            print(f"✅ Created HDF5 dataset: {h5_file}")
            
        except Exception as e:
            print(f"❌ Failed to create HDF5 for {split}: {e}")


def main():
    parser = argparse.ArgumentParser(description='Preprocess CSML data')
    parser.add_argument('--data_dir', type=str, default='data', 
                       help='Data directory path')
    parser.add_argument('--preprocess_images', action='store_true',
                       help='Preprocess images to consistent format')
    parser.add_argument('--validate', action='store_true',
                       help='Validate task data')
    parser.add_argument('--create_splits', action='store_true',
                       help='Create train/val/test splits')
    parser.add_argument('--statistics', action='store_true',
                       help='Compute dataset statistics')
    parser.add_argument('--cache', action='store_true',
                       help='Create preprocessed data cache')
    parser.add_argument('--hdf5', action='store_true',
                       help='Create HDF5 datasets')
    parser.add_argument('--all', action='store_true',
                       help='Run all preprocessing steps')
    
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    
    print("=" * 60) 
    print("CSML DATA PREPROCESSOR")
    print("=" * 60)
    print(f"📁 Data directory: {data_dir}")
    
    if args.create_splits or args.all:
        print("\n🔄 Creating data splits...")
        create_data_splits(data_dir)
    
    if args.preprocess_images or args.all:
        print("\n🖼️  Preprocessing images...")
        for split in ['train', 'val', 'test']:
            split_dir = data_dir / split
            if split_dir.exists():
                preprocess_images(split_dir)
    
    if args.validate or args.all:
        print("\n✅ Validating data...")
        for split in ['train', 'val', 'test']:
            split_dir = data_dir / split
            if split_dir.exists():
                print(f"\n--- Validating {split} split ---")
                validate_task_data(split_dir)
    
    if args.statistics or args.all:
        print("\n📊 Computing statistics...")
        compute_dataset_statistics(data_dir)
    
    if args.cache or args.all:
        print("\n🗄️  Creating data cache...")
        create_preprocessed_cache(data_dir)
    
    if args.hdf5 or args.all:
        print("\n💾 Creating HDF5 datasets...")
        create_hdf5_dataset(data_dir)
    
    if not any(vars(args).values()):
        print("ℹ️  No action specified. Use --help for options.")
    
    print("\n🎉 Data preprocessing completed!")


if __name__ == "__main__":
    main()
