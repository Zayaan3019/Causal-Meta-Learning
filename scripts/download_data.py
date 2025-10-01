#!/usr/bin/env python3
"""
Script to download and prepare datasets for CSML.
"""

import os
import sys
import argparse
import requests
from pathlib import Path
import zipfile
import tarfile
from tqdm import tqdm

project_root = Path(__file__).parent.parent
data_dir = project_root / "data"


def download_file(url: str, filepath: Path, chunk_size: int = 8192) -> None:
    """Download file with progress bar."""
    
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filepath, 'wb') as f, tqdm(
        desc=filepath.name,
        total=total_size,
        unit='B',
        unit_scale=True,
        unit_divisor=1024,
    ) as pbar:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                pbar.update(len(chunk))


def extract_archive(archive_path: Path, extract_to: Path) -> None:
    """Extract zip or tar archive."""
    
    if archive_path.suffix == '.zip':
        with zipfile.ZipFile(archive_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    elif archive_path.suffix in ['.tar', '.gz']:
        with tarfile.open(archive_path, 'r:*') as tar_ref:
            tar_ref.extractall(extract_to)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.suffix}")


def download_sample_dataset():
    """Download sample CausalWorld dataset."""
    
    # This would be a real URL in practice
    sample_url = "https://example.com/causal_world_sample.zip"
    
    print("📥 Downloading sample CausalWorld dataset...")
    
    # Create data directory
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # Download file
    archive_path = data_dir / "sample_dataset.zip"
    
    try:
        download_file(sample_url, archive_path)
        print("✅ Download completed")
        
        # Extract archive
        print("📦 Extracting dataset...")
        extract_archive(archive_path, data_dir)
        
        # Clean up archive
        archive_path.unlink()
        
        print("✅ Dataset ready!")
        
    except Exception as e:
        print(f"❌ Download failed: {e}")
        print("🔧 Generating synthetic dataset instead...")
        
        # Fallback: generate synthetic dataset
        from src.environments.causal_world import generate_datasets
        generate_datasets(num_train=100, num_val=20, num_test=20)


def setup_data_directories():
    """Create necessary data directories."""
    
    directories = [
        data_dir / "raw",
        data_dir / "processed", 
        data_dir / "train",
        data_dir / "val",
        data_dir / "test"
    ]
    
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
        print(f"📁 Created directory: {directory}")


def download_pretrained_models():
    """Download pre-trained CSML models."""
    
    models = {
        "csml_causal_world.ckpt": "https://example.com/models/csml_causal_world.ckpt",
        "baseline_causal_world.ckpt": "https://example.com/models/baseline_causal_world.ckpt"
    }
    
    models_dir = project_root / "models" / "pretrained"
    models_dir.mkdir(parents=True, exist_ok=True)
    
    for model_name, model_url in models.items():
        model_path = models_dir / model_name
        
        if model_path.exists():
            print(f"✅ Model already exists: {model_name}")
            continue
            
        print(f"📥 Downloading {model_name}...")
        
        try:
            download_file(model_url, model_path)
            print(f"✅ Downloaded: {model_name}")
        except Exception as e:
            print(f"❌ Failed to download {model_name}: {e}")


def verify_data_integrity():
    """Verify downloaded data integrity."""
    
    required_files = [
        data_dir / "train" / "tasks.json",
        data_dir / "val" / "tasks.json", 
        data_dir / "test" / "tasks.json"
    ]
    
    all_good = True
    
    for file_path in required_files:
        if file_path.exists():
            print(f"✅ Found: {file_path}")
        else:
            print(f"❌ Missing: {file_path}")
            all_good = False
    
    if all_good:
        print("🎉 All required data files present!")
    else:
        print("⚠️  Some data files are missing. Consider regenerating dataset.")
    
    return all_good


def main():
    parser = argparse.ArgumentParser(description='Download and prepare CSML datasets')
    parser.add_argument('--sample', action='store_true',
                       help='Download sample dataset')
    parser.add_argument('--models', action='store_true',
                       help='Download pre-trained models')
    parser.add_argument('--setup', action='store_true', 
                       help='Setup data directories')
    parser.add_argument('--verify', action='store_true',
                       help='Verify data integrity')
    parser.add_argument('--all', action='store_true',
                       help='Download everything')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("CSML DATA DOWNLOADER")
    print("=" * 60)
    
    if args.setup or args.all:
        print("\n📁 Setting up data directories...")
        setup_data_directories()
    
    if args.sample or args.all:
        print("\n📥 Downloading sample dataset...")
        download_sample_dataset()
    
    if args.models or args.all:
        print("\n🤖 Downloading pre-trained models...")
        download_pretrained_models()
    
    if args.verify or args.all:
        print("\n🔍 Verifying data integrity...")
        verify_data_integrity()
    
    if not any(vars(args).values()):
        print("ℹ️  No action specified. Use --help for options.")
    
    print("\n🎉 Data preparation completed!")


if __name__ == "__main__":
    main()
