#!/usr/bin/env python
"""Single-cluster evaluation script.

Evaluates a trained model on a single RNA cluster and computes all metrics.

Usage:
    python -m bioemu.test.run_evaluation \
        --checkpoint /path/to/checkpoint.pt \
        --cluster_dir /path/to/cluster_XXXX \
        --num_samples 100 \
        --output_dir ./results
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure bioemu is importable
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from bioemu.test.rna_metrics import analyze_ensemble
from bioemu.test.backbone_converter import export_backbone_pdb, get_converter

logger = logging.getLogger(__name__)


def load_model_and_sdes(checkpoint_path: Path, device: torch.device):
    """Load trained model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Torch device
        
    Returns:
        (score_model, sdes) tuple
    """
    from bioemu.training.train_diffusion import _instantiate_model
    
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Get config path from checkpoint or use default
    if 'config_path' in checkpoint:
        config_path = Path(checkpoint['config_path'])
    else:
        # Default config path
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
    elif 'model' in checkpoint:
        score_model.load_state_dict(checkpoint['model'])
    else:
        # Try loading directly as state_dict
        score_model.load_state_dict(checkpoint)
    
    score_model.eval()
    
    return score_model, sdes


def load_cluster_data(cluster_dir: Path):
    """Load ground truth structures from cluster directory.
    
    Args:
        cluster_dir: Path to cluster directory
        
    Returns:
        (sequence, positions, orientations, structure_ids) where:
        - sequence: Representative sequence string
        - positions: (N_gt, L, 3) ground truth positions
        - orientations: (N_gt, L, 3, 3) ground truth orientations
        - structure_ids: List of structure identifiers
    """
    from bioemu.training.rna_cluster_dataset import (
        RNAClusterDataset,
        _parse_backbone_from_pdb,
    )
    
    structure_dir = cluster_dir / "structure"
    input_data_path = cluster_dir / "input_data.json"
    
    if not input_data_path.exists():
        raise FileNotFoundError(f"No input_data.json in {cluster_dir}")
    
    with open(input_data_path) as f:
        cluster_data = json.load(f)
    
    cluster_id = list(cluster_data.keys())[0]
    members = cluster_data[cluster_id]
    
    # Extract representative ID from directory name
    dir_name = cluster_dir.name
    parts = dir_name.split("_", 2)
    rep_id = parts[2] if len(parts) >= 3 else None
    
    # Load MSA sequence as representative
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
    structure_ids = []
    
    for structure_id, score1, score2 in members:
        pdb_path = structure_dir / f"{structure_id}.pdb"
        if not pdb_path.exists():
            continue
        
        try:
            seq, pos, orient = _parse_backbone_from_pdb(pdb_path)
            all_positions.append(pos.numpy())
            all_orientations.append(orient.numpy())
            structure_ids.append(structure_id)
            
            if rep_sequence is None:
                rep_sequence = seq
        except Exception as e:
            logger.warning(f"Could not load {pdb_path}: {e}")
            continue
    
    if not all_positions:
        raise ValueError(f"No valid structures found in {cluster_dir}")
    
    # Pad to common length (use max length)
    max_len = max(p.shape[0] for p in all_positions)
    
    positions_padded = []
    orientations_padded = []
    for pos, orient in zip(all_positions, all_orientations):
        L = pos.shape[0]
        if L < max_len:
            # Pad with NaN
            pos_pad = np.full((max_len, 3), np.nan)
            pos_pad[:L] = pos
            orient_pad = np.zeros((max_len, 3, 3))
            orient_pad[:L] = orient
        else:
            pos_pad = pos
            orient_pad = orient
        positions_padded.append(pos_pad)
        orientations_padded.append(orient_pad)
    
    positions = np.stack(positions_padded)
    orientations = np.stack(orientations_padded)
    
    return rep_sequence, positions, orientations, structure_ids


def sample_from_model(
    score_model: torch.nn.Module,
    sdes: dict,
    cluster_dir: Path,
    num_samples: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample structures from model for a cluster.
    
    Args:
        score_model: Trained score model
        sdes: SDE dictionary
        cluster_dir: Path to cluster directory
        num_samples: Number of samples to generate
        device: Torch device
        
    Returns:
        (positions, orientations) arrays
    """
    from bioemu.training.train_diffusion import sample_structures
    from bioemu.training.rna_cluster_dataset import RNAClusterDataset
    
    # Create a minimal dataset to get the context
    dataset = RNAClusterDataset(
        data_root=cluster_dir.parent,
        split="all",
        max_seq_len=1000,
    )
    
    # Find records from this cluster
    cluster_name = cluster_dir.name
    cluster_records = [r for r in dataset.records if cluster_name in str(r.cluster_dir)]
    
    if not cluster_records:
        raise ValueError(f"No records found for cluster {cluster_name}")
    
    # Use first record as context
    record = cluster_records[0]
    chemgraph = dataset._process_record(record)
    
    if chemgraph is None:
        raise ValueError(f"Could not process record for sampling")
    
    # Sample
    samples_pos, samples_rot = sample_structures(
        score_model=score_model,
        sdes=sdes,
        context=chemgraph,
        num_samples=num_samples,
        device=device,
    )
    
    return samples_pos.cpu().numpy(), samples_rot.cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description="Evaluate model on single cluster")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint")
    parser.add_argument("--cluster_dir", type=str, required=True,
                        help="Path to cluster directory")
    parser.add_argument("--num_samples", type=int, default=100,
                        help="Number of samples to generate")
    parser.add_argument("--output_dir", type=str, default="./results",
                        help="Output directory")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device to use")
    parser.add_argument("--save_pdbs", action="store_true",
                        help="Save sampled structures as PDB files")
    parser.add_argument("--contact_threshold", type=float, default=8.0,
                        help="Contact distance threshold in Angstrom")
    
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    checkpoint_path = Path(args.checkpoint)
    cluster_dir = Path(args.cluster_dir)
    output_dir = Path(args.output_dir)
    device = torch.device(args.device)
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    score_model, sdes = load_model_and_sdes(checkpoint_path, device)
    
    logger.info(f"Loading ground truth from {cluster_dir}")
    sequence, gt_positions, gt_orientations, structure_ids = load_cluster_data(cluster_dir)
    logger.info(f"Loaded {len(gt_positions)} ground truth structures, L={len(sequence)}")
    
    logger.info(f"Generating {args.num_samples} samples...")
    pred_positions, pred_orientations = sample_from_model(
        score_model, sdes, cluster_dir, args.num_samples, device
    )
    logger.info(f"Generated {len(pred_positions)} samples")
    
    # Use first GT structure as reference
    reference_pos = gt_positions[0]
    
    logger.info("Computing metrics...")
    metrics = analyze_ensemble(
        pred_positions=pred_positions,
        gt_positions=gt_positions,
        reference_positions=reference_pos,
        contact_threshold=args.contact_threshold / 10.0,  # Convert Å to nm
    )
    
    # Print metrics
    logger.info("=" * 50)
    logger.info("Evaluation Results")
    logger.info("=" * 50)
    for key, value in sorted(metrics.items()):
        if isinstance(value, float):
            logger.info(f"  {key}: {value:.4f}")
        else:
            logger.info(f"  {key}: {value}")
    
    # Save results
    results = {
        'cluster_id': cluster_dir.name,
        'sequence': sequence,
        'num_gt': len(gt_positions),
        'num_samples': len(pred_positions),
        'metrics': metrics,
    }
    
    # Save as JSON
    with open(output_dir / "results.json", 'w') as f:
        json.dump(results, f, indent=2, default=str)
    
    # Save as pickle (includes numpy arrays)
    full_results = {
        **results,
        'pred_positions': pred_positions,
        'gt_positions': gt_positions,
        'structure_ids': structure_ids,
    }
    with open(output_dir / "results.pkl", 'wb') as f:
        pickle.dump(full_results, f)
    
    logger.info(f"Results saved to {output_dir}")
    
    # Save PDRs if requested
    if args.save_pdbs:
        pdb_dir = output_dir / "sampled_structures"
        pdb_dir.mkdir(exist_ok=True)
        
        for i, pos in enumerate(pred_positions[:10]):  # Save first 10
            pdb_path = pdb_dir / f"sample_{i:04d}.pdb"
            export_backbone_pdb(pos, sequence, pdb_path)
        
        logger.info(f"Saved {min(10, len(pred_positions))} sample PDBs to {pdb_dir}")


if __name__ == "__main__":
    main()
