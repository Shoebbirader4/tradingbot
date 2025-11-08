#!/usr/bin/env python3
"""
Memory-efficient model training script.
Automatically handles large datasets by reducing size for memory-constrained systems.
"""

import sys
import os
import pandas as pd
import psutil
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

def get_memory_info():
    """Get system memory information."""
    mem = psutil.virtual_memory()
    return {
        'total_gb': mem.total / (1024**3),
        'available_gb': mem.available / (1024**3),
        'percent_used': mem.percent
    }

def reduce_dataset_for_memory(input_file, output_file, max_samples=2000):
    """Reduce dataset size for memory-constrained training."""
    print(f"📊 Loading dataset: {input_file}")
    df = pd.read_csv(input_file, index_col=0)
    
    print(f"Original dataset: {len(df)} samples")
    
    if len(df) > max_samples:
        # Use most recent data
        df_reduced = df.tail(max_samples)
        df_reduced.to_csv(output_file)
        print(f"✅ Reduced dataset saved: {len(df_reduced)} samples → {output_file}")
        return output_file, len(df_reduced)
    else:
        print(f"✅ Dataset size OK: {len(df)} samples")
        return input_file, len(df)

def main():
    if len(sys.argv) < 3:
        print("Usage: python train_memory_efficient.py <features_file> <model_type>")
        print("Example: python train_memory_efficient.py data/ETH_USDT_5m_features.csv lstm")
        sys.exit(1)
    
    features_file = sys.argv[1]
    model_type = sys.argv[2]
    
    # Check memory
    mem_info = get_memory_info()
    print(f"\n💾 System Memory:")
    print(f"  Total: {mem_info['total_gb']:.2f} GB")
    print(f"  Available: {mem_info['available_gb']:.2f} GB")
    print(f"  Used: {mem_info['percent_used']:.1f}%")
    
    # Determine if we need to reduce dataset
    if model_type in ['lstm', 'tft']:
        if mem_info['available_gb'] < 3.0:
            print(f"\n⚠️  Low memory detected ({mem_info['available_gb']:.2f} GB available)")
            print("Reducing dataset size for memory-efficient training...")
            
            # Create reduced dataset
            base_name = Path(features_file).stem
            output_file = f"data/{base_name}_reduced.csv"
            
            max_samples = 2000 if model_type == 'lstm' else 1500
            reduced_file, sample_count = reduce_dataset_for_memory(
                features_file, output_file, max_samples
            )
            
            print(f"\n🤖 Training {model_type.upper()} model with {sample_count} samples...")
            print(f"Command: python src/cli.py train --features {reduced_file} --model-type {model_type}")
            
            # Execute training
            os.system(f"python src/cli.py train --features {reduced_file} --model-type {model_type}")
        else:
            print(f"\n✅ Sufficient memory available ({mem_info['available_gb']:.2f} GB)")
            print(f"🤖 Training {model_type.upper()} model with full dataset...")
            os.system(f"python src/cli.py train --features {features_file} --model-type {model_type}")
    else:
        # XGBoost doesn't need reduction
        print(f"\n🤖 Training {model_type.upper()} model (memory-efficient)...")
        os.system(f"python src/cli.py train --features {features_file} --model-type {model_type}")

if __name__ == "__main__":
    main()
