"""Evaluation metrics for RNA ensemble generation.

This module provides metrics adapted from AlphaFlow for evaluating RNA structure
ensembles. All metrics work on backbone C4' atom positions.

Key metrics:
- lddt_c4prime: Local Distance Difference Test
- drmsd: Distance RMSD
- alignment_rmsd: RMSD after Kabsch alignment
- rmsf_correlation: RMSF correlation between predicted and ground truth ensembles
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


# =============================================================================
# Utility Functions
# =============================================================================

def _to_numpy(tensor: torch.Tensor | np.ndarray) -> np.ndarray:
    """Convert tensor to numpy array."""
    if isinstance(tensor, torch.Tensor):
        return tensor.detach().cpu().numpy()
    return tensor


def _apply_mask(pos: np.ndarray, mask: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """Apply mask to positions, returning masked positions and valid indices."""
    if mask is None:
        return pos, np.arange(len(pos))
    
    valid_idx = np.where(mask > 0.5)[0]
    return pos[valid_idx], valid_idx


def compute_drmsd(
    pos1: torch.Tensor | np.ndarray,
    pos2: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray | None = None,
    eps: float = 1e-10,
) -> float:
    """Compute distance RMSD between two structures.
    
    dRMSD = sqrt(mean((d1_ij - d2_ij)^2))
    where d_ij is the pairwise distance matrix.
    
    This metric does not require alignment.
    
    Adapted from AlphaFlow for RNA C4' backbone atoms.
    
    Args:
        pos1: (L, 3) reference C4' positions
        pos2: (L, 3) predicted C4' positions
        mask: (L,) optional mask for valid residues
        eps: Small epsilon for numerical stability
    
    Returns:
        dRMSD value in Å (lower is better)
    """
    pos1 = _to_numpy(pos1)
    pos2 = _to_numpy(pos2)
    if mask is not None:
        mask = _to_numpy(mask)
    
    L = pos1.shape[0]
    
    # Create mask if not provided
    if mask is None:
        mask = np.ones(L)
    
    # Filter out NaN positions
    valid1 = np.isfinite(pos1).all(axis=-1)
    valid2 = np.isfinite(pos2).all(axis=-1)
    mask = mask * valid1 * valid2
    
    # Compute distance matrices
    dmat1 = np.sqrt(eps + np.sum((pos1[:, None, :] - pos1[None, :, :]) ** 2, axis=-1))
    dmat2 = np.sqrt(eps + np.sum((pos2[:, None, :] - pos2[None, :, :]) ** 2, axis=-1))
    
    # Mask for valid pairs (both residues must be valid, exclude diagonal)
    dists_to_score = mask[:, None] * mask[None, :] * (1.0 - np.eye(L))
    
    # Compute squared differences
    score = np.square(dmat1 - dmat2)
    
    total_weight = dists_to_score.sum()
    if total_weight < eps:
        return float('nan')
    
    drmsd = np.sqrt((score * dists_to_score).sum() / total_weight)
    return float(drmsd)


def compute_alignment_rmsd(
    pos1: torch.Tensor | np.ndarray,
    pos2: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray | None = None,
) -> float:
    """Compute RMSD with optimal Kabsch alignment.
    
    Aligns pos2 to pos1 using the Kabsch algorithm, then computes RMSD.
    
    Args:
        pos1: (L, 3) reference C4' positions
        pos2: (L, 3) positions to align and compare
        mask: (L,) optional mask for valid residues
    
    Returns:
        RMSD value in Å (lower is better), or NaN if too few valid positions
    """
    pos1 = _to_numpy(pos1)
    pos2 = _to_numpy(pos2)
    if mask is not None:
        mask = _to_numpy(mask)
    
    # Apply mask
    if mask is not None:
        valid = mask > 0.5
        pos1 = pos1[valid]
        pos2 = pos2[valid]
    
    # Filter out NaN
    valid1 = np.isfinite(pos1).all(axis=-1)
    valid2 = np.isfinite(pos2).all(axis=-1)
    valid = valid1 & valid2
    
    if valid.sum() < 3:
        return float('nan')
    
    pos1 = pos1[valid]
    pos2 = pos2[valid]
    
    # Center both structures
    c1 = pos1.mean(axis=0)
    c2 = pos2.mean(axis=0)
    p1 = pos1 - c1
    p2 = pos2 - c2
    
    # Compute correlation matrix and SVD
    H = p2.T @ p1
    U, S, Vt = np.linalg.svd(H)
    
    # Compute optimal rotation
    R = Vt.T @ U.T
    
    # Handle reflection case
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # Apply rotation and compute RMSD
    p2_aligned = p2 @ R
    diff = p1 - p2_aligned
    rmsd = np.sqrt((diff ** 2).sum() / len(pos1))
    
    return float(rmsd)


# =============================================================================
# RMSF (Root Mean Square Fluctuation)
# =============================================================================

def compute_rmsf(
    positions: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray | None = None,
) -> np.ndarray:
    """Compute Root Mean Square Fluctuation for each residue.
    
    RMSF measures the flexibility of each residue across an ensemble.
    
    Args:
        positions: (N_samples, L, 3) tensor of aligned positions
        mask: (L,) optional mask for valid residues
        
    Returns:
        (L,) array of RMSF values per residue
    """
    positions = _to_numpy(positions)
    
    # Compute mean position for each residue
    mean_pos = positions.mean(axis=0)  # (L, 3)
    
    # Compute deviation from mean
    deviations = positions - mean_pos[None, :, :]  # (N, L, 3)
    
    # Compute squared distances from mean
    sq_dist = (deviations ** 2).sum(axis=-1)  # (N, L)
    
    # RMSF = sqrt(mean squared distance)
    rmsf = np.sqrt(sq_dist.mean(axis=0))  # (L,)
    
    if mask is not None:
        mask = _to_numpy(mask)
        rmsf = rmsf * mask
    
    return rmsf


def compute_rmsf_correlation(
    pred_positions: torch.Tensor | np.ndarray,
    gt_positions: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray | None = None,
) -> float:
    """Compute Pearson correlation between predicted and GT RMSF.
    
    Args:
        pred_positions: (N_pred, L, 3) predicted ensemble positions
        gt_positions: (N_gt, L, 3) ground truth ensemble positions
        mask: (L,) optional mask for valid residues
        
    Returns:
        Pearson correlation coefficient [-1, 1]
    """
    rmsf_pred = compute_rmsf(pred_positions, mask=None)
    rmsf_gt = compute_rmsf(gt_positions, mask=None)
    
    # Apply mask if provided
    if mask is not None:
        mask = _to_numpy(mask)
        valid = mask > 0.5
        rmsf_pred = rmsf_pred[valid]
        rmsf_gt = rmsf_gt[valid]
    
    # Filter out NaN/Inf
    valid = np.isfinite(rmsf_pred) & np.isfinite(rmsf_gt)
    if valid.sum() < 3:
        return float('nan')
    
    rmsf_pred = rmsf_pred[valid]
    rmsf_gt = rmsf_gt[valid]
    
    # Compute Pearson correlation
    pred_centered = rmsf_pred - rmsf_pred.mean()
    gt_centered = rmsf_gt - rmsf_gt.mean()
    
    numerator = (pred_centered * gt_centered).sum()
    denominator = np.sqrt((pred_centered ** 2).sum() * (gt_centered ** 2).sum())
    
    if denominator < 1e-8:
        return float('nan')
    
    correlation = numerator / denominator
    return float(correlation)



# =============================================================================
# Ensemble Evaluation
# =============================================================================

def evaluate_ensemble(
    sampled_positions: torch.Tensor | np.ndarray,
    gt_positions: torch.Tensor | np.ndarray,
    masks: torch.Tensor | np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate sampled ensemble against ground truth ensemble.
    
    Three categories of metrics:
    1. Structure quality: drmsd, alignment_rmsd, lddt (single structure accuracy)
    2. Distribution quality: pairwise_rmsd, rmwd (ensemble coverage)
    3. Dynamics quality: rmsf_correlation (flexibility pattern)
    
    Args:
        sampled_positions: (N_samples, L, 3) predicted C4' positions
        gt_positions: (N_gt, L, 3) ground truth C4' positions
        masks: (N_gt, L) per-GT masks for valid residues
        mask: (L,) single mask (deprecated, use masks instead)
        
    Returns:
        Dictionary with all metrics
    """
    # Import metrics from test module
    from bioemu.test.rna_metrics import (
        compute_pairwise_rmsd,
        compute_rmsf_pearson,
        compute_rmwd,
    )
    
    sampled_positions = _to_numpy(sampled_positions)
    gt_positions = _to_numpy(gt_positions)
    
    n_samples = sampled_positions.shape[0]
    n_gt = gt_positions.shape[0]
    L = gt_positions.shape[1]
    
    # Handle masks: prefer masks over deprecated mask
    if masks is not None:
        masks = _to_numpy(masks)
    else:
        # No mask: all valid
        masks = np.ones((n_gt, L))
    
    metrics = {}
    
    # =========================================================================
    # 1. Distribution Quality Metrics (ensemble coverage)
    # =========================================================================
    # Pairwise RMSD (diversity within predicted ensemble)
    if n_samples >= 2:
        pairwise_rmsd = compute_pairwise_rmsd(sampled_positions)
        if np.isfinite(pairwise_rmsd):
            metrics["pairwise_rmsd"] = float(pairwise_rmsd)
    
    # RMWD (2-Wasserstein distance, used for checkpoint selection)
    if n_samples >= 2:
        rmwd_results = compute_rmwd(sampled_positions, gt_positions)
        if np.isfinite(rmwd_results["rmwd"]):
            metrics["rmwd"] = float(rmwd_results["rmwd"])
    
    # =========================================================================
    # 2. Dynamics Quality Metrics (flexibility pattern)
    # =========================================================================
    # RMSF correlation
    if n_samples >= 2 and n_gt >= 2:
        rmsf_corr = compute_rmsf_pearson(sampled_positions, gt_positions)
        if np.isfinite(rmsf_corr):
            metrics["rmsf_correlation"] = float(rmsf_corr)
    
    return metrics


def evaluate_single_pair(
    pred_pos: torch.Tensor | np.ndarray,
    gt_pos: torch.Tensor | np.ndarray,
    mask: torch.Tensor | np.ndarray | None = None,
) -> dict[str, float]:
    """Evaluate a single predicted structure against a single ground truth.
    
    Args:
        pred_pos: (L, 3) predicted C4' positions
        gt_pos: (L, 3) ground truth C4' positions
        mask: (L,) optional mask for valid residues
        
    Returns:
        Dictionary with lddt, drmsd, rmsd metrics
    """
    metrics = {}
    
    lddt = compute_lddt_c4prime(gt_pos, pred_pos, mask)
    drmsd = compute_drmsd(gt_pos, pred_pos, mask)
    rmsd = compute_alignment_rmsd(gt_pos, pred_pos, mask)
    
    if not np.isnan(lddt):
        metrics["lddt"] = lddt
    if not np.isnan(drmsd):
        metrics["drmsd"] = drmsd
    if not np.isnan(rmsd):
        metrics["rmsd"] = rmsd
    
    return metrics
