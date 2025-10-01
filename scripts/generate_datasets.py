#!/usr/bin/env python3
"""
Script to generate CausalWorld datasets.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.environments.causal_world import generate_datasets


def main():
    parser = argparse.ArgumentParser(description='Generate CausalWorld datasets')
    parser.add_argument('--num_train', type=int, default=1000, 
                       help='Number of training tasks')
    parser.add_argument('--num_val', type=int, default=200,
                       help='Number of validation tasks') 
    parser.add_argument('--num_test', type=int, default=200,
                       help='Number of test tasks')
    parser.add_argument('--output_dir', type=str, default='data',
                       help='Output directory')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    
    args = parser.parse_args()
    
    print("🚀 Generating CausalWorld datasets...")
    print(f"📊 Training tasks: {args.num_train}")
    print(f"📊 Validation tasks: {args.num_val}")
    print(f"📊 Test tasks: {args.num_test}")
    print(f"📁 Output directory: {args.output_dir}")
    
    generate_datasets(
        num_train=args.num_train,
        num_val=args.num_val,
        num_test=args.num_test,
        output_base_dir=args.output_dir
    )
    
    print("✅ Dataset generation completed!")


if __name__ == "__main__":
    main()
