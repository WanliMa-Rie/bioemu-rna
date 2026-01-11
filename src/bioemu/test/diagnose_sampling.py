#!/usr/bin/env python
"""Diagnose sampling quality vs ground truth.

This script:
1. Loads a trained model
2. Samples structures from a few clusters
3. Compares sampled vs GT statistics
4. Identifies if issue is in sampling or metric calculation
"""

import sys
import argparse
import torch
import numpy as np
from pathlib import Path
import random

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from omegaconf import OmegaConf
import hydra
from bioemu.training.rna_cluster_dataset import RNAClusterDataset, POS_SCALE
from bioemu.training.evaluation import compute_alignment_rmsd, compute_drmsd
from bioemu.test.rna_metrics import compute_rmwd
from bioemu.denoiser import dpm_solver, ddpm_sampler
from torch_geometric.data import Batch


def diagnose_sampling(
    checkpoint_path: str,
    model_config_path: str,
    data_root: str,
    num_clusters: int = 3,
    num_samples: int = 10,
    sampler_type: str = "dpm",
):
    """Diagnose sampling quality."""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # =========================================================================
    # 1. Load model and SDE
    # =========================================================================
    print("\n" + "=" * 70)
    print("1. LOADING MODEL")
    print("=" * 70)
    
    # Load model config
    config = OmegaConf.load(model_config_path)
    score_model = hydra.utils.instantiate(config.score_model)
    sdes = hydra.utils.instantiate(config.sdes)
    
    # Move model to device
    score_model = score_model.to(device)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Debug: print checkpoint keys
    print(f"  Checkpoint keys: {list(checkpoint.keys())}")
    
    # Try different key names for model state dict
    if 'model_state_dict' in checkpoint:
        score_model.load_state_dict(checkpoint['model_state_dict'])
    elif 'state_dict' in checkpoint:
        score_model.load_state_dict(checkpoint['state_dict'])
    elif 'model' in checkpoint:
        score_model.load_state_dict(checkpoint['model'])
    else:
        # Maybe checkpoint is the state dict itself
        score_model.load_state_dict(checkpoint)
    
    score_model.eval()
    
    print(f"  Loaded model from epoch {checkpoint.get('epoch', '?')}")
    train_loss = checkpoint.get('train_loss', None)
    if train_loss is not None:
        print(f"  Training loss: {train_loss:.4f}")
    
    # =========================================================================
    # 2. Load validation dataset
    # =========================================================================
    print("\n" + "=" * 70)
    print("2. LOADING DATASET")
    print("=" * 70)
    
    dataset = RNAClusterDataset(
        data_root=data_root,
        split="val",
        ensemble_k=1,
        representative_only=False,
    )
    print(f"  Loaded {len(dataset)} validation records")
    
    # Get unique clusters
    cluster_ids = list(set(r.cluster_id for r in dataset.records))
    print(f"  {len(cluster_ids)} unique clusters")
    
    # Select random clusters
    random.seed(42)
    selected_clusters = random.sample(cluster_ids, min(num_clusters, len(cluster_ids)))
    
    # =========================================================================
    # 3. Sample and compare
    # =========================================================================
    print("\n" + "=" * 70)
    print("3. SAMPLING AND COMPARISON")
    print("=" * 70)
    
    for cluster_id in selected_clusters:
        print(f"\n--- Cluster: {cluster_id} ---")
        
        # Get GT structures
        cluster_records = [r for r in dataset.records if r.cluster_id == cluster_id]
        print(f"  GT structures in cluster: {len(cluster_records)}")
        
        gt_positions_list = []
        gt_masks_list = []
        context = None
        
        for record in cluster_records:
            idx = dataset.records.index(record)
            chemgraph = dataset[idx]
            if chemgraph is None:
                continue
            
            pos = chemgraph.pos
            mask = chemgraph.residue_mask
            
            # Check for NaN in valid positions
            valid_mask = mask > 0.5
            if valid_mask.sum() > 0 and torch.isnan(pos[valid_mask]).any():
                continue
            
            gt_positions_list.append(pos)
            gt_masks_list.append(mask)
            if context is None:
                context = chemgraph
        
        if not gt_positions_list:
            print("  No valid GT structures, skipping")
            continue
        
        gt_positions = torch.stack(gt_positions_list)  # (N_gt, L, 3)
        gt_masks = torch.stack(gt_masks_list)  # (N_gt, L)
        
        # Compute GT statistics (only on valid positions)
        first_mask = gt_masks[0] > 0.5
        gt_valid = gt_positions[:, first_mask, :]
        
        print(f"\n  [GT Statistics]")
        print(f"    Sequence length: {gt_positions.shape[1]}")
        print(f"    Valid positions: {first_mask.sum().item()}/{gt_positions.shape[1]}")
        print(f"    GT mean: {gt_valid.mean(dim=(0,1)).tolist()}")
        print(f"    GT std: {gt_valid.std().item():.2f} Å")
        print(f"    GT range: [{gt_valid.min().item():.1f}, {gt_valid.max().item():.1f}]")
        
        # Sample structures
        print(f"\n  [Sampling {num_samples} structures...]")
        
        context = context.to(device)
        n = len(context.sequence)
        context = context.clone()
        context.pos = torch.full((n, 3), float("nan"), device=device)
        context.node_orientations = torch.full((n, 3, 3), float("nan"), device=device)
        
        # Create batch
        context_batch = Batch.from_data_list([context] * num_samples)
        context_batch = context_batch.to(device)
        
        with torch.no_grad():
            if sampler_type == "ddpm":
                sampled_batch = ddpm_sampler(
                    sdes=sdes,
                    batch=context_batch,
                    N=500,
                    score_model=score_model,
                    max_t=0.9,
                    eps_t=0.001,
                    device=device,
                )
            else:
                sampled_batch = dpm_solver(
                    sdes=sdes,
                    batch=context_batch,
                    N=100,
                    score_model=score_model,
                    max_t=0.9,
                    eps_t=0.001,
                    device=device,
                )
        
        # Extract sampled positions
        sampled_pos = sampled_batch.pos.view(num_samples, n, 3)  # (N_samples, L, 3)
        
        # Scale back to Angstroms
        sampled_pos = sampled_pos * POS_SCALE
        
        # Compute sampled statistics
        sampled_valid = sampled_pos[:, first_mask.to(device), :]
        
        print(f"\n  [Sampled Statistics]")
        print(f"    Sampled mean: {sampled_valid.mean(dim=(0,1)).tolist()}")
        print(f"    Sampled std: {sampled_valid.std().item():.2f} Å")
        print(f"    Sampled range: [{sampled_valid.min().item():.1f}, {sampled_valid.max().item():.1f}]")
        
        # Centroid difference
        gt_centroid = gt_valid.mean(dim=(0, 1))
        sampled_centroid = sampled_valid.mean(dim=(0, 1)).cpu()
        centroid_diff = torch.norm(gt_centroid - sampled_centroid).item()
        print(f"    Centroid diff: {centroid_diff:.2f} Å (should be ~0)")
        
        # STD ratio
        std_ratio = sampled_valid.std().item() / gt_valid.std().item()
        print(f"    STD ratio (sampled/GT): {std_ratio:.2f} (should be ~1.0)")
        
        # =====================================================================
        # 4. Compute metrics
        # =====================================================================
        print(f"\n  [Metrics]")
        
        # RMSD to first GT
        gt_first = gt_positions[0].to(device)
        mask_first = gt_masks[0].to(device)
        
        rmsds = []
        for i in range(num_samples):
            rmsd = compute_alignment_rmsd(sampled_pos[i], gt_first, mask=mask_first)
            if np.isfinite(rmsd):
                rmsds.append(rmsd)
        
        if rmsds:
            print(f"    Mean RMSD to first GT: {np.mean(rmsds):.2f} Å")
            print(f"    Min RMSD: {np.min(rmsds):.2f} Å")
        
        # RMWD (if multiple GTs)
        if len(gt_positions_list) >= 2:
            rmwd_result = compute_rmwd(
                sampled_pos.cpu().numpy(),
                gt_positions.cpu().numpy()
            )
            print(f"    RMWD: {rmwd_result['rmwd']:.2f} Å")
            print(f"    RMWD (mean): {rmwd_result['rmwd_mean']:.2f} Å")
            print(f"    RMWD (var): {rmwd_result['rmwd_var']:.2f} Å")
    
    print("\n" + "=" * 70)
    print("DIAGNOSIS COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--model_config", type=str, default="config/training/model_config.yaml")
    parser.add_argument("--data_root", type=str, default="/projects/u5cs/wanli/rna_cluster_data")
    parser.add_argument("--num_clusters", type=int, default=3)
    parser.add_argument("--num_samples", type=int, default=10)
    parser.add_argument("--sampler", type=str, default="dpm", choices=["dpm", "ddpm"])
    args = parser.parse_args()
    
    diagnose_sampling(
        checkpoint_path=args.checkpoint,
        model_config_path=args.model_config,
        data_root=args.data_root,
        num_clusters=args.num_clusters,
        num_samples=args.num_samples,
        sampler_type=args.sampler,
    )
