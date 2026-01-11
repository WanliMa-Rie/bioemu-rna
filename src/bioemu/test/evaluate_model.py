#!/usr/bin/env python
"""Full test set evaluation script.

Evaluates a trained model on the entire test split and aggregates metrics.

Usage:
    python -m bioemu.test.evaluate_model \
        --checkpoint /path/to/checkpoint.pt \
        --data_root /path/to/rna_cluster_data \
        --split test \
        --num_samples 100 \
        --output_dir ./test_results
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import pickle
import sys
import traceback
from multiprocessing import Pool
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import tqdm

# Ensure bioemu is importable
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from bioemu.test.rna_metrics import analyze_ensemble, aggregate_results
from bioemu.test.backbone_converter import export_backbone_pdb

logger = logging.getLogger(__name__)


def load_model_and_sdes(checkpoint_path: Path, device: torch.device):
    """Load trained model from checkpoint."""
    from bioemu.training.train_diffusion import _instantiate_model
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Get config path
    config_path = Path(__file__).parent.parent.parent.parent / "config" / "training" / "model_config.yaml"
    
    # Instantiate model and SDEs from config
    score_model, sdes = _instantiate_model(config_path)
    score_model = score_model.to(device)
    
    # SDEs don't need device transfer (they use input tensor's device)
    
    # Load weights (prefer EMA if available)
    # Checkpoint structure: {'model': state_dict, 'ema': {'decay': ..., 'shadow': state_dict}, ...}
    if 'ema' in checkpoint and isinstance(checkpoint['ema'], dict) and 'shadow' in checkpoint['ema']:
        # EMA only tracks requires_grad parameters, not buffers, so use strict=False
        score_model.load_state_dict(checkpoint['ema']['shadow'], strict=False)
        logger.info("Loaded EMA weights from shadow")
    elif 'model' in checkpoint:
        score_model.load_state_dict(checkpoint['model'])
        logger.info("Loaded model weights")
    else:
        # Try loading directly as state_dict
        score_model.load_state_dict(checkpoint)
    
    score_model.eval()
    
    return score_model, sdes


def get_test_clusters(data_root: Path, split: str = "test", seed: int = 42):
    """Get list of test cluster directories.
    
    Uses the same splitting logic as RNAClusterDataset.
    """
    import random
    
    cluster_dirs = sorted([
        d for d in data_root.iterdir()
        if d.is_dir() and d.name.startswith("cluster_")
    ])
    
    rng = random.Random(seed)
    cluster_dirs_shuffled = cluster_dirs.copy()
    rng.shuffle(cluster_dirs_shuffled)
    
    n_total = len(cluster_dirs_shuffled)
    n_train = int(n_total * 0.7)
    n_val = int(n_total * 0.15)
    
    if split == "train":
        return cluster_dirs_shuffled[:n_train]
    elif split == "val":
        return cluster_dirs_shuffled[n_train:n_train + n_val]
    elif split == "test":
        return cluster_dirs_shuffled[n_train + n_val:]
    else:
        return cluster_dirs


def load_cluster_gt(cluster_dir: Path) -> tuple:
    """Load ground truth structures from a cluster.
    
    All structures are aligned to the representative sequence length:
    - Shorter structures are padded by repeating the first residue
    - Longer structures are truncated
    
    Returns:
        (sequence, positions, orientations, structure_ids)
        - sequence: Representative sequence string
        - positions: (N_gt, L_rep, 3) positions aligned to rep length
        - orientations: (N_gt, L_rep, 3, 3) orientations aligned to rep length
        - structure_ids: List of structure identifiers
    """
    from bioemu.training.rna_cluster_dataset import _parse_backbone_from_pdb
    
    structure_dir = cluster_dir / "structure"
    input_data_path = cluster_dir / "input_data.json"
    
    with open(input_data_path) as f:
        cluster_data = json.load(f)
    
    cluster_id = list(cluster_data.keys())[0]
    members = cluster_data[cluster_id]
    
    # Extract rep ID from directory name
    dir_name = cluster_dir.name
    parts = dir_name.split("_", 2)
    rep_id = parts[2] if len(parts) >= 3 else None
    
    # Load representative sequence from MSA
    msa_path = cluster_dir / "msa" / f"{rep_id}.a3m"
    rep_sequence = None
    if msa_path.exists():
        with open(msa_path) as f:
            lines = f.readlines()
            seq_parts = []
            found_query = False
            for line in lines:
                line = line.strip()
                if line.startswith(">"):
                    if found_query:
                        break
                    found_query = True
                elif found_query:
                    seq_parts.append(line.upper().replace("T", "U"))
            if seq_parts:
                rep_sequence = "".join(seq_parts)
    
    # Load all structures
    all_positions = []
    all_orientations = []
    all_lengths = []
    structure_ids = []
    
    for structure_id, score1, score2 in members:
        pdb_path = structure_dir / f"{structure_id}.pdb"

        seq, pos, orient = _parse_backbone_from_pdb(pdb_path)
        all_positions.append(pos.numpy())
        all_orientations.append(orient.numpy())
        all_lengths.append(len(seq))
        structure_ids.append(structure_id)
 
    # Representative sequence length is the standard
    L_rep = len(rep_sequence)
    
    # Align all structures to representative length
    positions_aligned = []
    orientations_aligned = []
    
    for pos, orient, struct_len in zip(all_positions, all_orientations, all_lengths):
        if struct_len >= L_rep:
            # Truncate if longer
            pos_aligned = pos[:L_rep]
            orient_aligned = orient[:L_rep]
        else:
            # Pad by repeating first residue if shorter
            pos_aligned = np.zeros((L_rep, 3), dtype=pos.dtype)
            orient_aligned = np.zeros((L_rep, 3, 3), dtype=orient.dtype)
            
            pos_aligned[:struct_len] = pos
            orient_aligned[:struct_len] = orient
            
            # Repeat first residue for remaining positions
            for i in range(struct_len, L_rep):
                pos_aligned[i] = pos[0]
                orient_aligned[i] = orient[0]
        
        positions_aligned.append(pos_aligned)
        orientations_aligned.append(orient_aligned)
    
    positions = np.stack(positions_aligned)  # (N_gt, L_rep, 3)
    orientations = np.stack(orientations_aligned)  # (N_gt, L_rep, 3, 3)
    
    return rep_sequence, positions, orientations, structure_ids


def sample_for_cluster(
    score_model: torch.nn.Module,
    sdes: dict,
    dataset,  # Pre-loaded dataset
    cluster_dir: Path,
    num_samples: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample structures for a single cluster using pre-loaded dataset."""
    from bioemu.training.train_diffusion import sample_structures
    
    # Find records from this cluster
    cluster_name = cluster_dir.name
    cluster_records = [r for r in dataset.records if cluster_name in str(r.cluster_dir)]
    
    # Use first record as context
    record = cluster_records[0]
    chemgraph = dataset._process_record(record)
    
    # Sample
    with torch.no_grad():
        samples_pos, samples_rot = sample_structures(
            score_model=score_model,
            sdes=sdes,
            context=chemgraph,
            num_samples=num_samples,
            device=device,
        )
    
    return samples_pos.cpu().numpy(), samples_rot.cpu().numpy()


def evaluate_cluster(
    score_model: torch.nn.Module,
    sdes: dict,
    dataset,  # Pre-loaded dataset
    cluster_dir: Path,
    num_samples: int,
    device: torch.device,
    contact_threshold: float = 0.8,  # nm
    save_pdbs: bool = False,
    output_dir: Optional[Path] = None,
) -> dict:
    """Evaluate model on a single cluster."""
    cluster_name = cluster_dir.name
    
    try:
        # Load ground truth (aligned to rep sequence length)
        sequence, gt_positions, gt_orientations, structure_ids = load_cluster_gt(cluster_dir)
        
        L_rep = len(sequence)
        
        # Sample from model (should already be L_rep length)
        pred_positions, pred_orientations = sample_for_cluster(
            score_model, sdes, dataset, cluster_dir, num_samples, device
        )
        
        # Use first GT as reference
        reference_pos = gt_positions[0]
        
        # Compute metrics (no mask needed - all structures aligned to L_rep)
        metrics = analyze_ensemble(
            pred_positions=pred_positions,
            gt_positions=gt_positions,
            reference_positions=reference_pos,
            contact_threshold=contact_threshold,
        )
        
        results = {
            'cluster_id': cluster_name,
            'sequence_length': len(sequence),
            'num_gt': len(gt_positions),
            'num_samples': len(pred_positions),
            **metrics,
        }
        
        # Save PDRs if requested
        if save_pdbs and output_dir is not None:
            pdb_dir = output_dir / "sampled_structures" / cluster_name
            pdb_dir.mkdir(parents=True, exist_ok=True)
            
            for i, pos in enumerate(pred_positions[:5]):  # Save first 5
                pdb_path = pdb_dir / f"sample_{i:04d}.pdb"
                export_backbone_pdb(pos, sequence, pdb_path)
        
        # Generate diagnostic visualizations
        if output_dir is not None:
            try:
                from bioemu.test.visualization import create_diagnostic_report
                viz_dir = output_dir / "visualizations" / cluster_name
                create_diagnostic_report(
                    pred_positions, gt_positions, viz_dir, cluster_name
                )
            except ImportError:
                pass  # Visualization module not available
            except Exception as viz_e:
                logger.warning(f"Visualization failed for {cluster_name}: {viz_e}")
        
        return results
        
    except Exception as e:
        logger.warning(f"Error evaluating {cluster_name}: {e}")
        traceback.print_exc()
        return {'cluster_id': cluster_name, 'error': str(e)}


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on test set")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--data_root", type=str, required=True,
                        help="Path to RNA cluster data root")
    parser.add_argument("--split", type=str, default="test",
                        choices=["train", "val", "test", "all"],
                        help="Which split to evaluate")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of samples per cluster")
    parser.add_argument("--output_dir", type=str, default="./test_results",
                        help="Output directory")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use")
    parser.add_argument("--save_pdbs", action="store_true",
                        help="Save sampled structures as PDB files")
    parser.add_argument("--contact_threshold", type=float, default=8.0,
                        help="Contact distance threshold in Angstrom")
    parser.add_argument("--num_clusters", type=int, default=None,
                        help="Number of clusters to randomly sample for evaluation (default: all)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for cluster selection")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    checkpoint_path = Path(args.checkpoint)
    data_root = Path(args.data_root)
    output_dir = Path(args.output_dir)
    device = torch.device(args.device)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save arguments
    with open(output_dir / "args.json", 'w') as f:
        json.dump(vars(args), f, indent=2)
    
    print(f"Loading checkpoint from {checkpoint_path}")
    score_model, sdes = load_model_and_sdes(checkpoint_path, device)
    
    print(f"Getting {args.split} clusters from {data_root}")
    cluster_dirs = get_test_clusters(data_root, args.split, args.seed)
    
    # Randomly sample clusters if num_clusters is specified
    if args.num_clusters is not None and args.num_clusters < len(cluster_dirs):
        import random
        random.seed(args.seed)
        cluster_dirs = random.sample(cluster_dirs, args.num_clusters)
        print(f"Randomly selected {args.num_clusters} clusters for evaluation")
    
    from bioemu.training.rna_cluster_dataset import RNAClusterDataset

    dataset = RNAClusterDataset(
        data_root=data_root,
        split=args.split if args.split != "all" else "test",  # Use split for embeddings
        max_seq_len=1000,
    )
    
    # Evaluate each cluster
    all_results = []
    contact_threshold_nm = args.contact_threshold / 10.0
    
    for cluster_dir in tqdm.tqdm(cluster_dirs, desc="Evaluating"):
        results = evaluate_cluster(
            score_model=score_model,
            sdes=sdes,
            dataset=dataset,
            cluster_dir=cluster_dir,
            num_samples=args.num_samples,
            device=device,
            contact_threshold=contact_threshold_nm,
            save_pdbs=args.save_pdbs,
            output_dir=output_dir,
        )
        all_results.append(results)
    
    # Aggregate metrics
    aggregated = aggregate_results(all_results)
    
    summary_metrics = [
        ('pred_pairwise_rmsd_median', 'Pairwise RMSD (pred)'),
        ('gt_pairwise_rmsd_median', 'Pairwise RMSD (GT)'),
        ('rmsf_pearson_median', 'RMSF r'),
        ('rmwd_median', 'RMWD'),
        ('md_pca_w2_median', 'MD PCA W2'),
        ('joint_pca_w2_median', 'Joint PCA W2'),
        ('pc_sim_gt_0.5_pct', 'PC sim > 0.5 %'),
        ('weak_contacts_jaccard_median', 'Weak contacts J'),
        ('transient_contacts_jaccard_median', 'Transient contacts J'),
    ]
    
    # Save results
    # Per-cluster CSV
    df = pd.DataFrame(all_results)
    df.to_csv(output_dir / "per_cluster_results.csv", index=False)
    
    # Aggregated JSON
    with open(output_dir / "aggregated_results.json", 'w') as f:
        json.dump(aggregated, f, indent=2)
    
    print(f"Results saved to {output_dir}")
    
    # Print AlphaFlow-style summary table
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"{'Metric':<25} {'Value':>10}")
    print("-" * 37)
    print(f"{'Pairwise RMSD':<25} {aggregated.get('pred_pairwise_rmsd_median', float('nan')):>10.2f}")
    print(f"{'Pairwise RMSD (GT)':<25} {aggregated.get('gt_pairwise_rmsd_median', float('nan')):>10.2f}")
    print(f"{'RMSF r':<25} {aggregated.get('rmsf_pearson_median', float('nan')):>10.2f}")
    print(f"{'RMWD':<25} {aggregated.get('rmwd_median', float('nan')):>10.2f}")
    print(f"{'MD PCA W2':<25} {aggregated.get('md_pca_w2_median', float('nan')):>10.2f}")
    print(f"{'Joint PCA W2':<25} {aggregated.get('joint_pca_w2_median', float('nan')):>10.2f}")
    print(f"{'PC sim > 0.5 %':<25} {aggregated.get('pc_sim_gt_0.5_pct', float('nan')):>10.1f}")
    print(f"{'Weak contacts J':<25} {aggregated.get('weak_contacts_jaccard_median', float('nan')):>10.2f}")
    print(f"{'Transient contacts J':<25} {aggregated.get('transient_contacts_jaccard_median', float('nan')):>10.2f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
