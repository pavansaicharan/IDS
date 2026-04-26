"""
Create a truly RANDOM sample from Combined.csv for testing
Each run creates a DIFFERENT sample with varied class distribution
"""
import pandas as pd
import numpy as np
import time

# Use current time for truly random sampling (different every run!)
random_seed = int(time.time() * 1000) % (2**32)  # Use millisecond timestamp
np.random.seed(random_seed)

print("=" * 70)
print("Creating RANDOM Test Sample from Combined.csv")
print("=" * 70)
print(f"\nRandom Seed: {random_seed} (based on current timestamp)")

# Load the full dataset
print("\nLoading Combined.csv...")
df = pd.read_csv('Combined.csv')
print(f"Original dataset shape: {df.shape}")

# Determine target column
if 'Label' in df.columns:
    target_col = 'Label'
elif df.columns[-1]:
    target_col = df.columns[-1]
else:
    target_col = None

# Sample size: Random between 800-1200 rows
sample_size = np.random.randint(800, 1201)
print(f"\nRandom sample size: {sample_size} rows")

if target_col:
    print(f"\nTarget column: '{target_col}'")
    
    # Get unique classes
    classes = df[target_col].unique()
    print(f"Classes found: {list(classes)}")
    
    # RANDOM class distribution strategy
    # Instead of maintaining original distribution, create random balanced samples
    strategy = np.random.choice(['stratified', 'random', 'balanced'], p=[0.3, 0.3, 0.4])
    
    print(f"\nSampling Strategy: '{strategy}' (randomly chosen)")
    
    if strategy == 'stratified':
        # Maintain approximate original distribution
        sample_df = df.groupby(target_col, group_keys=False).apply(
            lambda x: x.sample(min(len(x), int(sample_size * len(x) / len(df))))
        )
        
        # Fill to exact sample size if needed
        if len(sample_df) < sample_size:
            remaining = sample_size - len(sample_df)
            additional = df[~df.index.isin(sample_df.index)].sample(n=remaining)
            sample_df = pd.concat([sample_df, additional])
        elif len(sample_df) > sample_size:
            sample_df = sample_df.sample(n=sample_size)
            
        print("  → Using original distribution proportions")
    
    elif strategy == 'balanced':
        # Create more balanced sample (better for testing)
        samples_per_class = sample_size // len(classes)
        remainder = sample_size % len(classes)
        
        sampled_dfs = []
        for i, cls in enumerate(classes):
            cls_df = df[df[target_col] == cls]
            n_samples = samples_per_class + (1 if i < remainder else 0)
            n_samples = min(n_samples, len(cls_df))  # Don't exceed available samples
            sampled_dfs.append(cls_df.sample(n=n_samples))
        
        sample_df = pd.concat(sampled_dfs)
        print("  → Using balanced distribution")
    
    else:  # random
        # Completely random sampling (no class consideration)
        sample_df = df.sample(n=min(sample_size, len(df)))
        print("  → Using completely random sampling")
    
    # Shuffle the sample
    sample_df = sample_df.sample(frac=1.0).reset_index(drop=True)
    
    print(f"\n{'='*50}")
    print("Class Distribution Comparison:")
    print(f"{'='*50}")
    
    print(f"\nOriginal Dataset:")
    for cls in classes:
        count = len(df[df[target_col] == cls])
        pct = (count / len(df)) * 100
        print(f"  {cls:<20} {count:>10,} ({pct:>5.2f}%)")
    
    print(f"\nSample Dataset:")
    for cls in classes:
        count = len(sample_df[sample_df[target_col] == cls])
        pct = (count / len(sample_df)) * 100
        print(f"  {cls:<20} {count:>10,} ({pct:>5.2f}%)")
    
else:
    # Simple random sampling if no label column
    print("\nNo label column found - using simple random sampling")
    sample_df = df.sample(n=min(sample_size, len(df)))

print(f"\n{'='*50}")
print(f"Final Sample Shape: {sample_df.shape}")
print(f"{'='*50}")

# Create unique filename based on timestamp
timestamp = time.strftime("%Y%m%d_%H%M%S")
output_file = f'test_sample_{timestamp}.csv'

# Save the sample
sample_df.to_csv(output_file, index=False)
print(f"\n✓ Random sample saved to: {output_file}")

# Also save as default test_sample.csv (for Flask app)
sample_df.to_csv('test_sample.csv', index=False)
print(f"✓ Also saved as: test_sample.csv (for Flask app)")

print("\n" + "=" * 70)
print("Random Sample Creation Complete!")
print("=" * 70)
print(f"\nKey Details:")
print(f"  • Random seed: {random_seed}")
print(f"  • Sample size: {sample_size} rows")
print(f"  • Strategy: {strategy if target_col else 'random'}")
print(f"  • Saved as: {output_file}")
print(f"\n💡 Each run creates a DIFFERENT random sample!")
print("   This helps test model robustness across various distributions.")
print("=" * 70)
