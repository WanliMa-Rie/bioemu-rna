#!/usr/bin/env python3
"""
Preprocess RNA cluster dataset and create cache for fast loading.

This script:
1. Parses all PDB files in the dataset
2. Computes torsion angles for each structure
3. Caches results to a pickle file

Usage:
    python scripts/preprocess_dataset.py --data_root /path/to/rna_cluster_data

After preprocessing, training will load cached data instantly.
"""

import argparse
import pickle
import sys
from pathlib import Path
from tqdm import tqdm
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from bioemu.training.rna_backbone_utils import parse_rna_pdb
from bioemu.training.rna_cluster_dataset import _compute_torsion_angles, get_sequence_from_aatype


def preprocess_cluster(cluster_dir: Path, verbose: bool = False):
    """Preprocess all structures in a cluster."""
    cluster_id = cluster_dir.name
    structure_dir = cluster_dir / "structure"
    
    if not structure_dir.exists():
        if verbose:
            print(f"  Skipping {cluster_id}: no structure directory")
        return None
    
    cluster_cache = {
        "cluster_id": cluster_id,
        "structures": {},
    }
    
    # Parse all PDB files in this cluster
    for pdb_file in structure_dir.glob("*.pdb"):
        structure_id = pdb_file.stem.replace("_structure", "")
        
        try:
            # Parse PDB
            parsed = parse_rna_pdb(str(pdb_file))
            
            # Get sequence
            sequence = get_sequence_from_aatype(parsed["aatype"])
            
            # Compute torsion angles
            torsion_sin_cos, torsion_mask = _compute_torsion_angles(parsed)
            
            # Cache parsed data
            cluster_cache["structures"][structure_id] = {
                "sequence": sequence,
                "aatype": parsed["aatype"],
                "atom_positions": parsed["atom_positions"],
                "atom_mask": parsed["atom_mask"],
                "torsion_sin_cos": torsion_sin_cos,
                "torsion_mask": torsion_mask,
            }
            
        except Exception as e:
            if verbose:
                print(f"    Failed to parse {pdb_file.name}: {e}")
            continue
    
    if not cluster_cache["structures"]:
        if verbose:
            print(f"  Skipping {cluster_id}: no valid structures")
        return None
    
    return cluster_cache


def main():
    parser = argparse.ArgumentParser(description="Preprocess RNA cluster dataset")
    parser.add_argument(
        "--data_root",
        type=str,
        required=True,
        help="Path to RNA cluster data root directory",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output cache file path (default: <data_root>/dataset_cache.pkl)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force reprocessing even if cache exists",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print detailed progress",
    )
    args = parser.parse_args()
    
    data_root = Path(args.data_root)
    if not data_root.exists():
        print(f"Error: Data root does not exist: {data_root}")
        sys.exit(1)
    
    # Determine output path
    if args.output:
        cache_file = Path(args.output)
    else:
        cache_file = data_root / "dataset_cache.pkl"
    
    # Check if cache already exists
    if cache_file.exists() and not args.force:
        print(f"Cache already exists: {cache_file}")
        print("Use --force to reprocess")
        sys.exit(0)
    
    print("=" * 80)
    print("RNA Cluster Dataset Preprocessing")
    print("=" * 80)
    print(f"Data root: {data_root}")
    print(f"Output cache: {cache_file}")
    print()
    
    # Find all cluster directories
    cluster_dirs = sorted([d for d in data_root.iterdir() if d.is_dir()])
    print(f"Found {len(cluster_dirs)} cluster directories")
    print()
    
    # Preprocess each cluster
    print("Preprocessing clusters...")
    cache = {
        "clusters": {},
        "version": "1.0",
    }
    
    num_clusters = 0
    num_structures = 0
    
    for cluster_dir in tqdm(cluster_dirs, desc="Processing clusters"):
        cluster_cache = preprocess_cluster(cluster_dir, verbose=args.verbose)
        
        if cluster_cache is not None:
            cluster_id = cluster_cache["cluster_id"]
            cache["clusters"][cluster_id] = cluster_cache
            num_clusters += 1
            num_structures += len(cluster_cache["structures"])
    
    print()
    print("=" * 80)
    print("Preprocessing Summary")
    print("=" * 80)
    print(f"Processed clusters: {num_clusters}")
    print(f"Processed structures: {num_structures}")
    print()
    
    # Save cache
    print(f"Saving cache to {cache_file}...")
    with open(cache_file, 'wb') as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    
    cache_size_mb = cache_file.stat().st_size / (1024 * 1024)
    print(f"Cache size: {cache_size_mb:.2f} MB")
    print()
    print("✅ Preprocessing complete!")
    print(f"   Cache saved to: {cache_file}")
    print()
    print("Next steps:")
    print("1. Run training - it will automatically detect and use the cache")
    print("2. Dataset loading will be ~100x faster!")


if __name__ == "__main__":
    main()
