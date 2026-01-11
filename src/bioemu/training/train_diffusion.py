"""Training script for the BioEmu diffusion score model with validation and wandb logging."""

from __future__ import annotations

import argparse
import collections
import json
import logging
import random
from pathlib import Path
from typing import Literal

import hydra
import numpy as np
import torch
import yaml
from omegaconf import OmegaConf
from torch_geometric.data.batch import Batch
from torch_geometric.loader import DataLoader
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from bioemu.chemgraph import ChemGraph
from bioemu.denoiser import dpm_solver, dpm_solver_preconditioned, get_score
from bioemu.so3_sde import rot_vf, rotvec_to_rotmat, apply_rotvec_to_rotmat
from bioemu.training.rna_cluster_dataset import RNAClusterDataset, POS_SCALE
from bioemu.training.gaussian_loss import riemannian_score_matching_loss
from bioemu.rna_backbone.data.all_atom import to_atom37_rna

from bioemu.training.evaluation import (
    evaluate_ensemble,
    compute_rmsf_correlation,
    compute_alignment_rmsd,
)

logger = logging.getLogger(__name__)


# =============================================================================
# Stratified loss utilities (for better training diagnostics)
# =============================================================================

def t_stratified_loss(
    t_values: np.ndarray, 
    loss_values: np.ndarray, 
    loss_name: str,
    num_bins: int = 4,
) -> dict[str, float]:
    """Compute stratified loss metrics across different time bins.
    
    Useful for diagnosing diffusion model training - different time regions
    have different loss characteristics:
    - High t (close to 1): Tests noise injection correctness
    - Low t (close to 0): Tests fine-grained denoising capability
    
    Args:
        t_values: (N,) array of diffusion times for each sample
        loss_values: (N,) array of loss values for each sample
        loss_name: Name prefix for the metrics (e.g., 'pos_loss')
        num_bins: Number of time bins (default 4: [0-0.25, 0.25-0.5, 0.5-0.75, 0.75-1.0])
        
    Returns:
        Dictionary mapping bin names to mean loss values, e.g.:
        {'pos_loss_t_0.00-0.25': 0.5, 'pos_loss_t_0.25-0.50': 0.3, ...}
    """
    t_values = np.asarray(t_values).flatten()
    loss_values = np.asarray(loss_values).flatten()
    
    if len(t_values) == 0 or len(loss_values) == 0:
        return {}
    
    # Ensure same length
    min_len = min(len(t_values), len(loss_values))
    t_values = t_values[:min_len]
    loss_values = loss_values[:min_len]
    
    bin_edges = np.linspace(0, 1, num_bins + 1)
    result = {}
    
    for i in range(num_bins):
        bin_low, bin_high = bin_edges[i], bin_edges[i + 1]
        mask = (t_values >= bin_low) & (t_values < bin_high)
        
        # Handle right edge for last bin
        if i == num_bins - 1:
            mask = (t_values >= bin_low) & (t_values <= bin_high)
        
        if np.sum(mask) > 0:
            bin_mean = float(np.mean(loss_values[mask]))
        else:
            bin_mean = float('nan')
        
        bin_name = f"{loss_name}_t_{bin_low:.2f}-{bin_high:.2f}"
        result[bin_name] = bin_mean
    
    return result

def _create_sampling_context(chemgraph: ChemGraph) -> ChemGraph:
    """Create a sampling context from a chemgraph (NaN pos/rot, keep embeddings)."""
    n = len(chemgraph.sequence)
    context = chemgraph.clone()
    context.pos = torch.full((n, 3), float("nan"))
    context.node_orientations = torch.full((n, 3, 3), float("nan"))
    return context

def _instantiate_model(config_path: Path) -> tuple[torch.nn.Module, dict[str, torch.nn.Module]]:
    config = OmegaConf.load(config_path)
    score_model = hydra.utils.instantiate(config.score_model)
    sdes = hydra.utils.instantiate(config.sdes)
    return score_model, sdes

def _add_noise(
    batch,
    sdes: dict[str, torch.nn.Module],
    t: torch.Tensor,
) -> tuple:
    """Draw a noisy sample at diffusion time t."""
    batch_idx = batch.batch
    node_times = t[batch_idx]
    
    noisy_pos = sdes["pos"].sample_marginal(batch.pos, node_times, batch_idx=batch_idx)
    noisy_rot = sdes["node_orientations"].sample_marginal(
        batch.node_orientations, node_times, batch_idx=batch_idx
    )
    noisy_batch = batch.replace(pos=noisy_pos, node_orientations=noisy_rot)
    return noisy_batch, node_times



def _score_matching_loss(
    *,
    clean_batch,
    noisy_batch,
    sdes: dict[str, torch.nn.Module],
    t: torch.Tensor,
    score_model: torch.nn.Module,
    sigma_eps: float,
    # Loss weights
    rotation_weight: float = 1.0,           # Rotation loss weight
    position_weight: float = 1.0,           # Translation loss weight
    torsion_weight: float = 1.0,            # Torsion loss weight
    bb_atom_loss_weight: float = 1.0,       # Backbone loss weight
    dist_mat_loss_weight: float = 1.0,      # Distance matrix loss weight
    aux_loss_weight: float = 1.0,           # Global auxiliary loss weight
    # Thresholds for certain losses
    aux_loss_threshold: float = 0.25,       # Auxiliary losses (only for t > threshold)
    torsion_t_threshold: float = 0.0,       # Torsion loss (only for t > threshold)
    # Scaling parameters
    bb_atom_scale: float = 1.0,             # Scale for backbone atom loss
    # Self-conditioning options
    sc_pos: torch.Tensor | None = None,     # Self-conditioning positions [N, 3]
    # Other options
    t_normalize_clip: float = 0.9,       # Clip for norm_scale = 1 - min(t, clip)
    
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute score-matching loss using Dense Batch format.
    
    Converts sparse batch to dense [B, L, ...] using to_dense_batch for reliable loss computation.
    """
    from torch_geometric.utils import to_dense_batch
    
    batch_idx = clean_batch.batch   # [N,]
    batch_size = t.shape[0]
    node_times = t[batch_idx]   # [N,]
    device = t.device

    mask = getattr(clean_batch, "residue_mask", None)

    # ================== GROUND TRUTH COMPUTATION ==================
    # Position score: -(x_t - α_t * x_0) / σ_t
    alpha_t, sigma_t = sdes["pos"].mean_coeff_and_std(
        x=clean_batch.pos, t=node_times, batch_idx=None
    )   # alpha_t: [N, 3], sigma_t: [N, 1]
    gt_pos_score = -(noisy_batch.pos - alpha_t * clean_batch.pos) / (sigma_t + sigma_eps)

    # Rotation score: rot score = compute_score(rot_vf(R0, Rt), t)
    gt_rot_vf = rot_vf(clean_batch.node_orientations, noisy_batch.node_orientations)  # [N, 3]
    gt_rot_score = sdes["node_orientations"].compute_score(
        rotation_vectors=gt_rot_vf, t=node_times, batch_idx=batch_idx
    )  # [N, 3]

    # Torsion angles
    gt_torsion = clean_batch.torsion_angles_sin_cos  # [N, 8, 2]
    gt_torsion_mask = clean_batch.torsion_angles_mask  # [N, 8]

    # ================== MODEL PREDICTION ==================
    model_output = score_model(noisy_batch, t, sc_pos=sc_pos)
    pred_x0_pos = model_output["x0_pos"]  # [N, 3]
    pred_x0_rot = model_output["x0_rot"]  # [N, 3, 3]
    pred_torsion = model_output.get("torsion_angles")  # [N, 8, 2] or None

    # For rotation, we still train via score matching on SO(3):
    # pred_rot_score = compute_score(rot_vf(R0_hat, Rt), t)
    pred_rot_vf = rot_vf(pred_x0_rot, noisy_batch.node_orientations)  # [N, 3]
    pred_rot_score = sdes["node_orientations"].compute_score(
        rotation_vectors=pred_rot_vf,
        t=node_times,
        batch_idx=batch_idx,
    )  # [N, 3]

    # ================== CONVERT TO DENSE BATCH ==================
    from torch_geometric.utils import to_dense_batch
    
    # Map all relevant sparse tensors to a dictionary for batch processing
    sparse_map = {
        "gt_pos_score": gt_pos_score, "pred_x0_pos": pred_x0_pos, "gt_rot_score": gt_rot_score, 
        "pred_rot_score": pred_rot_score, "mask": mask.float(), "clean_pos": clean_batch.pos, 
        "noisy_pos": noisy_batch.pos, "alpha_t": alpha_t, "sigma_t": sigma_t,
        "noisy_rot": noisy_batch.node_orientations, "clean_rot": clean_batch.node_orientations, 
        "pred_x0_rot": pred_x0_rot, "pred_torsion": pred_torsion, 
        "gt_torsion": gt_torsion, "gt_torsion_mask": gt_torsion_mask
    }
    
    d = {}
    dense_mask = None
    for k, v in sparse_map.items():
        dv, dm = to_dense_batch(v, batch_idx)
        d[k] = dv
        if dense_mask is None: dense_mask = dm
            
    # Composite mask and counts
    loss_mask = d["mask"] * dense_mask.float()  # [B, L]
    num_res = loss_mask.sum(dim=-1)  # [B,]
    
    # Sample-wise normalization scale
    t_clipped = torch.clamp(t, max=t_normalize_clip)
    norm_scale = (1 - t_clipped).view(-1, 1, 1, 1)

    # ================== POSITION LOSS ==================
    pos_x0_mse = ((d["clean_pos"] - d["pred_x0_pos"]) ** 2).sum(dim=-1) * loss_mask  # [B, L]
    pos_x0_loss = (pos_x0_mse.sum(dim=-1) / num_res) * position_weight  # [B,]

    # ================== ROTATION LOSS ==================
    rot_score_scaling = sdes["node_orientations"].get_score_scaling(node_times, batch_idx=batch_idx)
    rot_scaling_dense, _ = to_dense_batch(rot_score_scaling, batch_idx)
    
    rot_mse = torch.sum((d["gt_rot_score"] - d["pred_rot_score"]) ** 2, dim=-1) * loss_mask
    rot_loss = (torch.sum((rot_mse / (rot_scaling_dense**2 + 1e-10)), dim=-1) / num_res) * rotation_weight

    # ================== TORSION LOSS ==================
    torsion_diff = (d["gt_torsion"] - d["pred_torsion"]) ** 2
    torsion_loss = (torch.sum(torsion_diff.view(batch_size, -1, 16), dim=-1) * loss_mask).sum(dim=-1) / (num_res * 8)

    # ================== BB ATOM LOSS ==================
    pred_all_atoms = to_atom37_rna(d["pred_x0_pos"], d["pred_x0_rot"], torch.ones_like(loss_mask).bool(), torsions=d["pred_torsion"].view(batch_size, -1, 16) if d["pred_torsion"] is not None else None)
    gt_all_atoms = to_atom37_rna(d["clean_pos"], d["clean_rot"], torch.ones_like(loss_mask).bool(), torsions=d["gt_torsion"].view(batch_size, -1, 16))
    
    bb_idx = [2, 3, 6]  # C3', C4', O4'
    pred_bb = pred_all_atoms[:, :, bb_idx, :] * bb_atom_scale / norm_scale
    gt_bb = gt_all_atoms[:, :, bb_idx, :] * bb_atom_scale / norm_scale
    
    bb_atom_loss = ((gt_bb - pred_bb)**2).sum(dim=(-1, -2)) * loss_mask
    bb_atom_loss = bb_atom_loss.sum(dim=-1) / (num_res * 3)
    
    # ================== DISTANCE MATRIX LOSS ==================
    B, L_atoms = gt_bb.shape[0], gt_bb.shape[1]
    gt_flat = gt_bb.view(B, L_atoms * 3, 3)
    pred_flat = pred_bb.view(B, L_atoms * 3, 3)
    
    mask_flat = loss_mask.unsqueeze(-1).expand(-1, -1, 3).reshape(B, -1)
    pair_mask = mask_flat.unsqueeze(2) * mask_flat.unsqueeze(1)
    pair_mask = pair_mask * (~torch.eye(gt_flat.shape[1], device=device).bool().unsqueeze(0))
    
    dist_mse = (torch.cdist(gt_flat, gt_flat) - torch.cdist(pred_flat, pred_flat))**2
    dist_mat_loss = (dist_mse * pair_mask).sum(dim=(1,2)) / (pair_mask.sum(dim=(1,2)) + 1e-10)

    # ================== COMBINE LOSSES ==================
    aux_mask = (t > aux_loss_threshold).float()
    final_loss = pos_x0_loss + rot_loss + aux_mask * aux_loss_weight * (bb_atom_loss * bb_atom_loss_weight + dist_mat_loss * dist_mat_loss_weight + torsion_loss * torsion_weight)
    
    stats = {
        "pos_loss": float(pos_x0_loss.mean()), "rot_loss": float(rot_loss.mean()),
        "bb_atom_loss": float(bb_atom_loss.mean()), "dist_mat_loss": float(dist_mat_loss.mean()),
        "torsion_loss": float(torsion_loss.mean())
    }
    return final_loss.mean(), stats


# def _gaussian_score_matching_loss(
#     *,
#     clean_batch,
#     noisy_batch,
#     sdes: dict[str, torch.nn.Module],
#     t: torch.Tensor,
#     score_model: torch.nn.Module,
#     sigma_eps: float,
#     rotation_weight: float,
#     position_weight: float = 1.0,
#     lambda_ens: float = 1.0,
#     ensemble_batches: list = None,  # List of K clean batches from same cluster (optional)
#     torsion_weight: float = 1.0,
# ) -> tuple[torch.Tensor, dict[str, float]]:
#     """Compute score-matching loss with Riemannian modeling (Decoupled Position/Orientation).
    
#     This computes:
#     1. Position: Riemannian NLL with Kronecker-factorized covariance (3x3 Local + NxN Global)
#     2. Rotation: Standard Euclidean MSE (no covariance modeling)
    
#     When ensemble_batches is provided (K > 1), computes:
#     - Ensemble NLL: -log[(1/K) * Σ_k exp(-0.5 * ||z_k||²)] for position
#     - Plus log-determinant regularization
    
#     The loss combines mean prediction accuracy with learned uncertainty.
#     """
#     batch_idx = clean_batch.batch   # [N,]
#     node_times = t[batch_idx]   # [N,]
    
#     # Compute target scores for anchor structure
#     alpha_t, sigma_t = sdes["pos"].mean_coeff_and_std(
#         x=clean_batch.pos, t=node_times, batch_idx=batch_idx
#     )
#     # Training target is SCALED SCORE = -(x_t - α*x_0) / σ_t = -ε (in Å space)
#     # Model internally uses nm but outputs in Å, so target is also in Å
#     # Flatten sigma_t if needed
#     if sigma_t.dim() > 1:
#         sigma_t_flat = sigma_t[:, 0]
#     else:
#         sigma_t_flat = sigma_t
#     target_pos = -(noisy_batch.pos - alpha_t * clean_batch.pos) / (sigma_t_flat.unsqueeze(-1) + sigma_eps)

#     rot_vectors = rot_vf(clean_batch.node_orientations, noisy_batch.node_orientations)
#     target_rot = sdes["node_orientations"].compute_score(
#         rotation_vectors=rot_vectors,
#         t=node_times,
#         batch_idx=batch_idx,
#     )

#     # Model predicts x0; derive the scaled score (-eps) for position, and SO(3) score for rotation.
#     model_output = score_model(noisy_batch, t)
#     pred_x0_pos = model_output["x0_pos"]  # [N, 3]
#     pred_x0_rot = model_output["x0_rot"]  # [N, 3, 3]

#     # Position training target is SCALED SCORE = -eps
#     predicted_pos = -(noisy_batch.pos - alpha_t * pred_x0_pos) / (sigma_t_flat.unsqueeze(-1) + sigma_eps)

#     pred_rot_vectors = rot_vf(pred_x0_rot, noisy_batch.node_orientations)
#     predicted_rot = sdes["node_orientations"].compute_score(
#         rotation_vectors=pred_rot_vectors,
#         t=node_times,
#         batch_idx=batch_idx,
#     )

#     predicted = {"pos": predicted_pos, "node_orientations": predicted_rot}
#     for key in ["L_local_params", "C_global", "dense_mask", "torsion_angles"]:
#         if key in model_output:
#             predicted[key] = model_output[key]
    
#     mask = getattr(clean_batch, "residue_mask", None)
#     if mask is None:
#         mask = torch.ones(clean_batch.pos.shape[0], device=clean_batch.pos.device)
#     else:
#         mask = mask.float()
    
#     # Check if variance outputs are present
#     if "L_local_params" not in predicted or "C_global" not in predicted:
#         raise ValueError("Model must predict variance (L_local_params, C_global) when var_enabled=True. "
#                         "Ensure predict_var=True in model config.")
    
#     # Get score_scaling for rotation (CRITICAL for correct loss scaling)
#     score_scaling = sdes["node_orientations"].get_score_scaling(node_times, batch_idx=batch_idx)  # [N,]
    
#     # Get sigma_t for position (flatten if needed)
#     if sigma_t.dim() > 1:
#         sigma_t_flat = sigma_t[:, 0]
#     else:
#         sigma_t_flat = sigma_t  # [N,]
    
#     # Collect all K position target scores for ensemble (rotation only uses anchor)
#     if ensemble_batches is not None and len(ensemble_batches) > 1:
#         all_target_pos = []
#         for k_batch in ensemble_batches:
#             if k_batch is None:
#                 continue
#             k_alpha_t, k_sigma_t = sdes["pos"].mean_coeff_and_std(
#                 x=k_batch.pos, t=node_times, batch_idx=batch_idx
#             )
#             # Training target is SCALED SCORE in Å space
#             if k_sigma_t.dim() > 1:
#                 k_sigma_t_flat = k_sigma_t[:, 0]
#             else:
#                 k_sigma_t_flat = k_sigma_t
#             k_target_pos = -(noisy_batch.pos - k_alpha_t * k_batch.pos) / (k_sigma_t_flat.unsqueeze(-1) + sigma_eps)
#             all_target_pos.append(k_target_pos)
        
#         # Ensemble mode: position uses K targets, rotation uses anchor only
#         var_loss, var_stats = riemannian_score_matching_loss(
#             pred_score_pos=predicted["pos"],
#             pred_score_rot=predicted["node_orientations"],
#             target_score_pos=target_pos,
#             target_score_rot=target_rot,  # Anchor only
#             L_local_params=predicted["L_local_params"],
#             C_global=predicted["C_global"],
#             batch_idx=batch_idx,
#             mask=mask,
#             dense_mask=predicted["dense_mask"],
#             t=t,
#             sigma_t=sigma_t_flat,
#             score_scaling=score_scaling,
#             rotation_weight=rotation_weight,
#             position_weight=position_weight,
#             lambda_ens=lambda_ens,
#             ensemble_targets_pos=all_target_pos,
#         )
#     else:
#         # Standard mode: single anchor
#         var_loss, var_stats = riemannian_score_matching_loss(
#             pred_score_pos=predicted["pos"],
#             pred_score_rot=predicted["node_orientations"],
#             target_score_pos=target_pos,
#             target_score_rot=target_rot,
#             L_local_params=predicted["L_local_params"],
#             C_global=predicted["C_global"],
#             batch_idx=batch_idx,
#             mask=mask,
#             dense_mask=predicted["dense_mask"],
#             t=t,
#             sigma_t=sigma_t_flat,           # NEW: for σ_t² weighting
#             score_scaling=score_scaling,    # NEW: for rotation scaling
#             rotation_weight=rotation_weight,
#             position_weight=position_weight,
#             lambda_ens=lambda_ens,
#         )
#     # Add torsion auxiliary loss (anchor only)
#     pred_torsions = predicted.get("torsion_angles", None)
#     gt_torsions = getattr(clean_batch, "torsion_angles", None)
#     if gt_torsions is None:
#         gt_torsions = getattr(clean_batch, "torsion_angles_sin_cos", None)
#     if pred_torsions is not None and gt_torsions is not None:
#         tors_loss = _compute_torsion_loss(pred_torsions, gt_torsions, mask)
#         var_loss = var_loss + torsion_weight * tors_loss
#         var_stats["torsion_loss"] = float(tors_loss.detach().cpu())
#     else:
#         var_stats.setdefault("torsion_loss", 0.0)
#     # Stats already include pos_loss, rot_loss from riemannian_score_matching_loss
#     return var_loss, var_stats


def _compute_batch_loss(
    clean_batch,
    score_model: torch.nn.Module,
    sdes: dict[str, torch.nn.Module],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    """Unified entry point for both training and validation loss computation.
    
    Returns:
        loss: Total scalar loss
        stats: Dictionary of sub-losses
        t: The time values used for noise
    """
    # 1. Handle potential list of batches (ensemble mode)
    ensemble_batches = None
    if isinstance(clean_batch, list):
        ensemble_batches = [b.to(device) if b is not None else None for b in clean_batch]
        clean_batch = ensemble_batches[0]
    else:
        clean_batch = clean_batch.to(device)

    # 2. Add noise
    batch_size = clean_batch.num_graphs
    t = torch.rand(batch_size, device=device) * (1.0 - args.t_eps) + args.t_eps
    noisy_batch, _ = _add_noise(clean_batch, sdes=sdes, t=t)

    # 3. Self-conditioning (if enabled in model)
    sc_pos = None
    if args.self_conditioning and random.random() > 0.5:
        with torch.no_grad():
            # TODO: self-conditioning
            sc_pos = score_model(noisy_batch, t, sc_pos=None)["x0_pos"].detach()

    # 4. Forward pass and compute loss
    if args.var_enabled:
        loss, stats = _gaussian_score_matching_loss(
            clean_batch=clean_batch,
            noisy_batch=noisy_batch,
            ensemble_batches=ensemble_batches,
            sdes=sdes,
            t=t,
            score_model=score_model,
            sigma_eps=args.sigma_eps,
            rotation_weight=args.rotation_loss_weight,
            position_weight=args.translation_loss_weight,
            lambda_ens=args.var_lambda_ens,
            torsion_weight=args.torsion_loss_weight,
        )
    else:
        loss, stats = _score_matching_loss(
            clean_batch=clean_batch,
            noisy_batch=noisy_batch,
            sdes=sdes,
            t=t,
            score_model=score_model,
            sigma_eps=args.sigma_eps,
            rotation_weight=args.rotation_loss_weight,
            position_weight=args.translation_loss_weight,
            torsion_weight=args.torsion_loss_weight,
            bb_atom_loss_weight=args.bb_atom_loss_weight,
            dist_mat_loss_weight=args.dist_mat_loss_weight,
            aux_loss_weight=args.aux_loss_weight,
            aux_loss_threshold=args.aux_loss_threshold,
            torsion_t_threshold=args.torsion_t_threshold,
            bb_atom_scale=args.bb_atom_scale,
            sc_pos=sc_pos,
            t_normalize_clip=args.t_normalize_clip,
        )
    return loss, stats, t


def _compute_se3_distance(pos1, rot1, mask1, pos2, rot2, mask2, rotation_weight=1.0):
    """
    Compute pairwise SE(3) distance between two structures, considering masks.
    pos: [L, 3]
    rot: [L, 3, 3]
    mask: [L]
    """
    # Create combined mask (only compare residues valid in BOTH structures)
    # Also exclude NaN positions
    finite_mask1 = torch.isfinite(pos1).all(dim=-1) & torch.isfinite(rot1.view(-1, 9)).all(dim=-1).view(pos1.shape[0])
    finite_mask2 = torch.isfinite(pos2).all(dim=-1) & torch.isfinite(rot2.view(-1, 9)).all(dim=-1).view(pos2.shape[0])
    mask = mask1 * mask2 * finite_mask1.float() * finite_mask2.float()
    valid_count = mask.sum()
    
    if valid_count < 1e-4:
        # Return a zero tensor that maintains gradient flow
        return (pos1.sum() * 0.0) + (rot1.sum() * 0.0)
        
    # Replace NaN with 0 for safe computation
    pos1_safe = torch.where(torch.isfinite(pos1), pos1, torch.zeros_like(pos1))
    pos2_safe = torch.where(torch.isfinite(pos2), pos2, torch.zeros_like(pos2))
    rot1_safe = torch.where(torch.isfinite(rot1), rot1, torch.eye(3, device=rot1.device).unsqueeze(0).expand_as(rot1))
    rot2_safe = torch.where(torch.isfinite(rot2), rot2, torch.eye(3, device=rot2.device).unsqueeze(0).expand_as(rot2))
    
    # Position: sum of squared distances over valid atoms
    diff_pos = pos1_safe - pos2_safe
    dist_sq_per_res = (diff_pos**2).sum(dim=-1)
    dist_pos = (dist_sq_per_res * mask).sum() / valid_count
    
    # Rotation: Chordal distance^2 = 6 - 2*Tr(R1 R2^T)
    R_rel = torch.bmm(rot1_safe, rot2_safe.transpose(-1, -2)) # [L, 3, 3]
    trace = R_rel.diagonal(dim1=-2, dim2=-1).sum(-1) # [L]
    
    dist_rot_per_res = 6.0 - 2.0 * trace
    dist_rot = (dist_rot_per_res * mask).sum() / valid_count
    
    return dist_pos + rotation_weight * dist_rot



def _collate_fn(data_list):
    """Simple collate function for batching."""
    valid_data = [d for d in data_list if d is not None]
    if not valid_data:
        return None
    return Batch.from_data_list(valid_data)


@torch.no_grad()
def sample_structures(
    score_model: torch.nn.Module,
    sdes: dict[str, torch.nn.Module],
    context: ChemGraph,
    num_samples: int,
    device: torch.device,
    use_preconditioned: bool = True,
    max_t: float = 0.99,
    sampler_type: str = "dpm",
    num_steps: int = 50,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample structures from the model for a given context.
    
    Returns:
        samples_pos: (num_samples, N, 3) in normalized units (need * POS_SCALE for Å)
    """
    score_model.eval()
    context_batch = Batch.from_data_list([context] * num_samples).to(device)

    model_predicts_var = getattr(score_model, 'predict_var', False) or \
                         getattr(getattr(score_model, 'model_nn', object()), 'predict_var', False)
    
    sampler_fn = dpm_solver_preconditioned if (model_predicts_var and use_preconditioned) else dpm_solver
    sampled_batch = sampler_fn(
        sdes=sdes, batch=context_batch, N=num_steps, score_model=score_model,
        max_t=max_t, eps_t=0.001, device=device,
        **({"use_preconditioned": True} if model_predicts_var and use_preconditioned else {})
    )

    sampled_list = sampled_batch.to_data_list()
    positions = torch.stack([x.pos for x in sampled_list])
    
    score_model.train()
    return positions


@torch.no_grad()
def validate_sampling(
    score_model: torch.nn.Module,
    sdes: dict[str, torch.nn.Module],
    val_dataset: RNAClusterDataset,
    device: torch.device,
    num_clusters: int = 5,
    num_samples_per_cluster: int = 10,
    max_t: float = 0.99,
    sampler_type: str = "dpm",
    num_steps: int = 50,
    **kwargs,  # Ignore unused args like save_dir, eval_num
) -> dict[str, float]:
    """Validate model by sampling structures and computing ensemble metrics (RMWD, RMSF correlation)."""
    logger.info("Running ensemble sampling validation...")
    
    available_clusters = list(val_dataset._cluster_to_indices.keys())
    selected_clusters = random.sample(available_clusters, min(num_clusters, len(available_clusters)))
    
    all_metrics = collections.defaultdict(list)
    
    for cluster_id in selected_clusters:
        # Load all GT structures for this cluster
        indices = val_dataset._cluster_to_indices[cluster_id]
        chemgraphs = []
        for idx in indices:
            cg = val_dataset[idx]
            if cg is not None:
                chemgraphs.append(cg.to(device))
        
        if not chemgraphs:
            continue
        
        gt_positions = torch.stack([d.pos for d in chemgraphs]) * POS_SCALE  # (N_gt, L, 3) in Å
        gt_masks = torch.stack([d.residue_mask for d in chemgraphs])      # (N_gt, L)
        context = _create_sampling_context(chemgraphs[0])
        
        # Sample structures
        try:
            sampled_pos = sample_structures(
                score_model, sdes, context, num_samples_per_cluster, device, max_t=max_t, num_steps=num_steps
            )
            sampled_pos = sampled_pos * POS_SCALE  # Scale to Å
        except Exception as e:
            logger.warning(f"Sampling failed for {cluster_id}: {e}")
            continue
        
        # Evaluate
        cluster_metrics = evaluate_ensemble(sampled_pos, gt_positions, gt_masks)
        for k, v in cluster_metrics.items():
            all_metrics[k].append(v)
    
    return {f"val_{k}": sum(v) / len(v) for k, v in all_metrics.items() if v}


@torch.no_grad()
def str_validate_sampling(
    score_model: torch.nn.Module,
    sdes: dict[str, torch.nn.Module],
    val_dataset: RNAClusterDataset,
    device: torch.device,
    num_str: int = 20,
    max_t: float = 0.99,
    sampler_type: str = "dpm",
    num_steps: int = 50,
) -> dict[str, float]:
    """Validate model by sampling single structures and computing RMSD to GT."""
    logger.info(f"Running single-structure RMSD validation (num_str={num_str})...")
    
    n_val = len(val_dataset)
    selected_indices = random.sample(range(n_val), min(num_str, n_val))
    rmsd_values = []
    
    for idx in selected_indices:
        chemgraph = val_dataset[idx]
        chemgraph = chemgraph.to(device)
        context = _create_sampling_context(chemgraph)
        
        try:
            sampled_pos = sample_structures(score_model, sdes, context, 1, device, max_t=max_t, num_steps=num_steps)
            rmsd = compute_alignment_rmsd(chemgraph.pos.cpu() * POS_SCALE, sampled_pos.cpu() * POS_SCALE, chemgraph.residue_mask.cpu())
            if not np.isnan(rmsd):
                rmsd_values.append(rmsd)
                logger.debug(f"  {chemgraph.system_id}: RMSD={rmsd:.3f}Å")
        except Exception as e:
            logger.warning(f"  Failed structure {getattr(chemgraph, 'system_id', idx)}: {e}")
    
    mean_rmsd = sum(rmsd_values) / len(rmsd_values) if rmsd_values else float('inf')
    logger.info(f"  Mean val_rmsd: {mean_rmsd:.4f}Å (n={len(rmsd_values)})")
    return {"val_rmsd": mean_rmsd}


@torch.no_grad()
def validate_loss(
    score_model: torch.nn.Module,
    sdes: dict[str, torch.nn.Module],
    val_dataloader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    max_batches: int = 50,
) -> dict[str, float]:
    """Compute validation loss on a subset of validation data."""
    score_model.eval()
    val_stats = collections.defaultdict(float)
    num_batches = 0
    
    for i, clean_batch in enumerate(val_dataloader):
        if i >= max_batches: break
            
        loss, stats, _ = _compute_batch_loss(clean_batch, score_model, sdes, args, device)
        
        val_stats["total_loss"] += float(loss.cpu())
        for k, v in stats.items():
            val_stats[k] += v
        num_batches += 1
    
    score_model.train()
    return {f"val_{k}": v / num_batches for k, v in val_stats.items()}



# =============================================================================
# Dataset and DataLoader
# =============================================================================

def collate_fn_filter_none(batch):
    """Custom collate function that filters out None values.
    
    Note: With num_workers > 0, if all items are None, we return an empty
    batch that will be skipped in the training loop.
    """
    from torch_geometric.loader.dataloader import Collater
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        # Return a special marker that training loop can detect and skip
        # We can't return None with multiprocessing, so return empty list
        return None
    collater = Collater(None, None)
    return collater(batch)



def _collate_fn_ensemble(batch):
    """Collate function for ensemble mode (K structures per sample).
    
    Input:  [[CG_A1, CG_A2, CG_A3],  ← B个样本, 每个有 K_i 个结构
             [CG_B1, CG_B2],
             [CG_C1, CG_C2, CG_C3]]

         ↓ 转置

    Output: [Batch(CG_A1, CG_B1, CG_C1),   ← K_max 个 Batch
             Batch(CG_A2, CG_B2, CG_C2),   ← 每个 Batch 有 B 个结构
             Batch(CG_A3, None,  CG_C3)]   ← B2 没有第3个, 填 None
    
    This way because all the structures in a batch use one noisy input.
    """
    from torch_geometric.loader.dataloader import Collater
    
    K_per_sample = [len(item) if isinstance(item, list) else 1 for item in batch]
    K = max(K_per_sample)
    B = len(batch)

    shuffled_batch = []
    for item in batch:
        if isinstance(item, list) and len(item) > 1:
            anchor_idx = random.randint(0, len(item) - 1)
            reordered = [item[anchor_idx]] + [item[i] for i in range(len(item)) if i != anchor_idx]
            shuffled_batch.append(reordered)
        else:
            shuffled_batch.append(item if isinstance(item, list) else [item])
    # Transpose: from [[s1_1, s1_2, ..., s1_K], [s2_1, s2_2, ..., s2_K], ...]
    # to [[s1_1, s2_1, ...], [s1_2, s2_2, ...], ..., [s1_K, s2_K, ...]]
    ensemble_batches = []
    collater = Collater(None, None)
    
    for k in range(K):
        k_structures = []
        for sample in shuffled_batch:
            if k < len(sample) and sample[k] is not None:
                k_structures.append(sample[k])
        if k_structures:
            ensemble_batches.append(collater(k_structures))
        else:
            ensemble_batches.append(None)
    
    return ensemble_batches


def _create_dataset(
    args: argparse.Namespace,
    split: Literal["train", "val", "test", "all"] = "all",
) -> RNAClusterDataset:
    """Create dataset for the specified split."""

    ensemble_k = 1
    if getattr(args, 'var_enabled', False) and split == "train":
        ensemble_k = getattr(args, 'var_ensemble_k', 1)
    
    
    return RNAClusterDataset(
        data_root=args.cluster_data_root,
        split=split,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.split_seed,
        ensemble_k=ensemble_k,
        new_data=getattr(args, 'new_data', False),
        real_structure=getattr(args, 'real_structure', False),
    )


# =============================================================================
# Main training loop
# =============================================================================

def train(args: argparse.Namespace) -> None:
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")
    logger.info(f"Training config: batch_size={args.batch_size}")
    logger.info(f"Data root: {args.cluster_data_root}")
    logger.info(f"Validation every {args.val_every} epochs")
    
    # Gaussian Distribution Score (variance prediction) config
    var_enabled = getattr(args, 'var_enabled', False)
    var_lambda_ens = getattr(args, 'var_lambda_ens', 1.0)
    if var_enabled:
        logger.info(f"Gaussian Distribution Score ENABLED: lambda_ens={var_lambda_ens}")
    else:
        logger.info("Gaussian Distribution Score: disabled (standard MSE loss)")
    
    # Initialize wandb
    use_wandb = args.use_wandb and WANDB_AVAILABLE
    if args.use_wandb and not WANDB_AVAILABLE:
        logger.warning("wandb requested but not installed. Install with: pip install wandb")
    
    if use_wandb:
        run = wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name,
            config=vars(args),
        )
        # Define epoch as the x-axis for all metrics
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")
        logger.info(f"wandb initialized: project={args.wandb_project}, run={run.name}")
        logger.info(f"wandb run URL: {run.url}")
    else:
        logger.info(f"wandb disabled (use_wandb={args.use_wandb}, WANDB_AVAILABLE={WANDB_AVAILABLE})")


    # Setup datasets
    train_dataset = _create_dataset(args, split="train")
    
    # Choose collate function based on ensemble_k
    ensemble_k = getattr(args, 'var_ensemble_k', 1) if var_enabled else 1
    
    # For ensemble mode with K > 1, use _collate_fn_ensemble
    # Use num_workers=0 to avoid multiprocessing issues with tuple returns
    if var_enabled and ensemble_k > 1:
        train_collate_fn = _collate_fn_ensemble
        train_num_workers = 0  # Avoid multiprocessing issues with complex returns
        logger.info(f"Ensemble mode: K={ensemble_k} structures per sample, batch_size={args.batch_size}, num_workers=0")
    else:
        train_collate_fn = _collate_fn
        train_num_workers = args.num_workers
    
    dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=train_num_workers,
        collate_fn=train_collate_fn,
    )
    
    # Validation dataset
    val_dataset = _create_dataset(args, split="val")
    val_dataloader = None
    if len(val_dataset) > 0:
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_fn_filter_none,
        )
        logger.info(f"Validation set: {len(val_dataset)} structures")

    # Setup model
    score_model, sdes = _instantiate_model(Path(args.model_config))
    score_model.to(device)
    score_model.train()
    
    # Validate model configuration matches training config
    if var_enabled:
        # Check if model supports variance prediction
        has_predict_var = getattr(score_model, 'predict_var', False)
        if hasattr(score_model, 'model_nn'):
            has_predict_var = getattr(score_model.model_nn, 'predict_var', False)
        
        if not has_predict_var:
            raise ValueError(
                f"Configuration mismatch:\n"
                f"  training.var.enabled = True\n"
                f"  model.predict_var = {has_predict_var}\n"
                f"\n"
                f"Gaussian variance mode requires model to predict variance!\n"
                f"Please set 'predict_var: true' in {args.model_config}"
            )
        logger.info("✓ Model variance prediction validated: predict_var=True")

    # Log model architecture and parameters
    total_params = sum(p.numel() for p in score_model.parameters())
    trainable_params = sum(p.numel() for p in score_model.parameters() if p.requires_grad)
    logger.info("=" * 60)
    logger.info("Model Architecture:")
    logger.info("=" * 60)
    logger.info(f"\n{score_model}")
    logger.info("=" * 60)
    logger.info("Parameter Summary:")
    logger.info("=" * 60)
    logger.info(f"Total parameters:     {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    logger.info("=" * 60)

    # Setup sdes
    for key in sdes:
        if isinstance(sdes[key], torch.nn.Module):
            sdes[key] = sdes[key].to(device)

    # Setup optimizer
    optimizer_name = str(getattr(args, "optimizer", "Adam")).lower()
    if optimizer_name == "adamw":
        optimizer_cls = torch.optim.AdamW
    elif optimizer_name == "adam":
        optimizer_cls = torch.optim.Adam
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    optimizer = optimizer_cls(
        score_model.parameters(),
        lr=args.learning_rate,
        betas=(args.beta1, args.beta2),
        eps=args.epsilon,
        weight_decay=args.weight_decay,
    )

    # Setup output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "training_args.json").write_text(json.dumps(vars(args), indent=2))
    
    # Validation log
    val_log_path = output_dir / "validation_log.json"
    val_history = []

    global_step = 0
    
    # Best checkpoint tracking (lower is better)
    best_rmwd = float('inf')
    best_rmsd = float('inf')  # For single-structure validation mode

    # Training loop
    for epoch in range(args.epochs):
        epoch_iter = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        # Accumulators for epoch-level statistics
        epoch_loss_sum = 0.0
        epoch_pos_loss_sum = 0.0
        epoch_rot_loss_sum = 0.0
        epoch_bb_atom_loss_sum = 0.0
        epoch_dist_mat_loss_sum = 0.0
        epoch_torsion_loss_sum = 0.0
        epoch_num_batches = 0
        
        # Accumulators for stratified loss logging (per-sample t and losses)
        epoch_t_values = []
        epoch_batch_pos_loss = []
        epoch_batch_rot_loss = []
        epoch_batch_total_loss = []
        
        for batch_idx_in_loader, clean_batch in enumerate(epoch_iter):
            if clean_batch is None:
                continue
            
            # Use unified entry point for loss computation
            optimizer.zero_grad()
            loss, stats, t = _compute_batch_loss(clean_batch, score_model, sdes, args, device)

            # Backward pass
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(score_model.parameters(), args.grad_clip)
            optimizer.step()
                    
            global_step += 1
            epoch_loss_sum += float(loss.detach().cpu())
            epoch_pos_loss_sum += stats.get("pos_loss", 0.0)
            epoch_rot_loss_sum += stats.get("rot_loss", 0.0)
            epoch_bb_atom_loss_sum += stats.get("bb_atom_loss", 0.0)
            epoch_dist_mat_loss_sum += stats.get("dist_mat_loss", 0.0)
            epoch_torsion_loss_sum += stats.get("torsion_loss", 0.0)
            epoch_num_batches += 1
            epoch_iter.set_postfix(loss=float(loss.detach().cpu()), **stats)
            
            # Collect per-sample t and losses for stratified logging
            t_np = t.detach().cpu().numpy()
            epoch_t_values.extend(t_np.tolist())
            # Repeat batch-level loss for each sample in batch (approximate stratification)
            batch_size = (t.shape[0])
            epoch_batch_total_loss.extend([float(loss.detach().cpu())] * batch_size)
            epoch_batch_pos_loss.extend([stats.get('pos_loss', 0.0)] * batch_size)
            epoch_batch_rot_loss.extend([stats.get('rot_loss', 0.0)] * batch_size)

        # Prepare epoch-level statistics for logging
        epoch_metrics = {}
        if epoch_num_batches > 0:
            epoch_avg_loss = epoch_loss_sum / epoch_num_batches
            epoch_avg_pos_loss = epoch_pos_loss_sum / epoch_num_batches
            epoch_avg_rot_loss = epoch_rot_loss_sum / epoch_num_batches
            epoch_avg_bb_atom_loss = epoch_bb_atom_loss_sum / epoch_num_batches
            epoch_avg_dist_mat_loss = epoch_dist_mat_loss_sum / epoch_num_batches
            epoch_avg_torsion_loss = epoch_torsion_loss_sum / epoch_num_batches
            epoch_metrics.update({
                "train/loss": epoch_avg_loss,
                "train/pos_loss": epoch_avg_pos_loss,
                "train/rot_loss": epoch_avg_rot_loss,
                "train/bb_atom_loss": epoch_avg_bb_atom_loss,
                "train/dist_mat_loss": epoch_avg_dist_mat_loss,
                "train/torsion_loss": epoch_avg_torsion_loss,
                "epoch": epoch + 1,
            })
            
            # # Compute stratified losses (by time bins) for better training diagnostics
            # if len(epoch_t_values) > 0:
            #     t_arr = np.array(epoch_t_values)
                
            #     # Stratified total loss
            #     stratified_total = t_stratified_loss(t_arr, np.array(epoch_batch_total_loss), "loss")
            #     for k, v in stratified_total.items():
            #         if not np.isnan(v):
            #             epoch_metrics[f"train/{k}"] = v
                
            #     # Stratified position loss
            #     stratified_pos = t_stratified_loss(t_arr, np.array(epoch_batch_pos_loss), "pos_loss")
            #     for k, v in stratified_pos.items():
            #         if not np.isnan(v):
            #             epoch_metrics[f"train/{k}"] = v
                
            #     # Stratified rotation loss
            #     stratified_rot = t_stratified_loss(t_arr, np.array(epoch_batch_rot_loss), "rot_loss")
            #     for k, v in stratified_rot.items():
            #         if not np.isnan(v):
            #             epoch_metrics[f"train/{k}"] = v

        # Validation every N epochs
        if (epoch + 1) % args.val_every == 0 and val_dataloader is not None:
            logger.info(f"=== Validation at epoch {epoch + 1} ===")
            
        
            # 1. Validation loss
            val_loss_metrics = validate_loss(
                score_model=score_model,
                sdes=sdes,
                val_dataloader=val_dataloader,
                device=device,
                args=args,
            )
            for k, v in val_loss_metrics.items():
                logger.info(f"  {k}: {v:.6f}")
            
            # 2. Sampling quality metrics
            if getattr(args, 'val_str', False):
                # Single-structure RMSD validation mode
                sampling_metrics = str_validate_sampling(
                    score_model=score_model,
                    sdes=sdes,
                    val_dataset=val_dataset,
                    device=device,
                    num_str=getattr(args, 'val_num_str', 20),
                    max_t=args.sampling_max_t,
                    sampler_type=getattr(args, 'sampler_type', 'dpm'),
                    num_steps=getattr(args, 'sampling_steps', 50),
                )
            else:
                # Ensemble validation mode (RMWD, RMSF, etc.)
                sampling_metrics = validate_sampling(
                    score_model=score_model,
                    sdes=sdes,
                    val_dataset=val_dataset,
                    device=device,
                    num_clusters=args.val_num_clusters,
                    num_samples_per_cluster=args.val_num_samples,
                    max_t=args.sampling_max_t,
                    sampler_type=getattr(args, 'sampler_type', 'dpm'),
                    num_steps=getattr(args, 'sampling_steps', 50),
                )

            for k, v in sampling_metrics.items():
                logger.info(f"  {k}: {v:.6f}")
            
            # Map validation metrics to wandb format
            for k, v in val_loss_metrics.items():
                epoch_metrics[f"val/{k.replace('val_', '')}"] = v
            for k, v in sampling_metrics.items():
                epoch_metrics[f"val/{k.replace('val_', '')}"] = v
            
            # Log validation results to local file
            val_entry = {
                "epoch": epoch + 1,
                "step": global_step,
                **val_loss_metrics,
                **sampling_metrics,
            }
            val_history.append(val_entry)
            val_log_path.write_text(json.dumps(val_history, indent=2))
            
            # Save best checkpoint based on validation mode
            if getattr(args, 'val_str', False):
                # Single-structure mode: track RMSD (lower is better)
                current_rmsd = sampling_metrics.get("val_rmsd", float('inf'))
                if current_rmsd < best_rmsd:
                    best_rmsd = current_rmsd
                    best_ckpt_path = output_dir / "checkpoint_best.pt"
                    best_ckpt = {
                        "model": score_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": global_step,
                        "epoch": epoch,
                        "best_rmsd": best_rmsd,
                    }
                    torch.save(best_ckpt, best_ckpt_path)
                    logger.info(f"  ✓ New best rmsd: {best_rmsd:.4f} - Saved to {best_ckpt_path}")
            else:
                # Ensemble mode: track RMWD (lower is better)
                current_rmwd = sampling_metrics.get("val_rmwd", float('inf'))
                if current_rmwd < best_rmwd:
                    best_rmwd = current_rmwd
                    best_ckpt_path = output_dir / "checkpoint_best.pt"
                    best_ckpt = {
                        "model": score_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "step": global_step,
                        "epoch": epoch,
                        "best_rmwd": best_rmwd,
                    }
                    torch.save(best_ckpt, best_ckpt_path)
                    logger.info(f"  ✓ New best rmwd: {best_rmwd:.4f} - Saved to {best_ckpt_path}")
                

        # Log everything to wandb once per epoch
        if use_wandb and epoch_metrics:
            wandb.log(epoch_metrics, step=global_step, commit=True)


    # Final checkpoint
    final_ckpt = output_dir / "checkpoint_final.pt"
    torch.save(
        {
            "model": score_model.state_dict(),
        },
        final_ckpt,
    )
    logger.info("Training complete. Model saved to %s", final_ckpt)
    
    # Finish wandb
    if use_wandb:
        wandb.finish()



# =============================================================================
# Config and argument parsing
# =============================================================================

def _config_to_defaults(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    defaults: dict[str, object] = {}
    data = cfg.get("data", {})
    
    defaults["cluster_data_root"] = data.get("cluster_data_root")
    defaults["train_ratio"] = data.get("train_ratio", 0.7)
    defaults["val_ratio"] = data.get("val_ratio", 0.15)
    defaults["test_ratio"] = data.get("test_ratio", 0.15)
    defaults["split_seed"] = data.get("split_seed", 42)
    defaults["use_representatives_only"] = data.get("use_representatives_only")
    defaults["num_workers"] = data.get("num_workers")
    defaults["coordinate_scale"] = data.get("coordinate_scale", 1.0)
    defaults["ensemble_mode"] = data.get("ensemble", True)  # New: ensemble mode toggle
    defaults["new_data"] = data.get("new_data", False)  # New: new input_data.json format
    defaults["real_structure"] = data.get("real_structure", False)  # Only use experimental structures

    model = cfg.get("model", {})
    defaults["model_config"] = model.get("config_path")

    training = cfg.get("training", {})
    defaults["epochs"] = training.get("epochs")
    defaults["batch_size"] = training.get("batch_size")
    defaults["grad_clip"] = training.get("grad_clip")
    defaults["checkpoint_every"] = training.get("checkpoint_every")
    defaults["output_dir"] = training.get("output_dir")
    defaults["val_every"] = training.get("val_every", 5)
    defaults["val_num_clusters"] = training.get("val_num_clusters", 5)
    defaults["val_num_samples"] = training.get("val_num_samples", 10)
    defaults["sampling_max_t"] = training.get("sampling_max_t", 0.99)
    defaults["sampler_type"] = training.get("sampler_type", "dpm")
    defaults["sampling_steps"] = training.get("sampling_steps", 50)
    defaults["monitor_train_sampling"] = training.get("monitor_train_sampling", False)
    # Single-structure validation mode
    defaults["val_str"] = training.get("val_str", False)
    defaults["val_num_str"] = training.get("val_num_str", 20)
    if "rotation_loss_weight" in training:
        defaults["rotation_loss_weight"] = training.get("rotation_loss_weight")
    if "translation_loss_weight" in training:
        defaults["translation_loss_weight"] = training.get("translation_loss_weight")
    if "torsion_loss_weight" in training:
        defaults["torsion_loss_weight"] = training.get("torsion_loss_weight")
    if "sigma_eps" in training:
        defaults["sigma_eps"] = training.get("sigma_eps")
    if "t_eps" in training:
        defaults["t_eps"] = training.get("t_eps")
    ema_cfg = training.get("ema", {})
    defaults["use_ema"] = ema_cfg.get("enabled")
    defaults["ema_decay"] = ema_cfg.get("decay")
    
    # Wandb config
    wandb_cfg = cfg.get("wandb", {})
    defaults["use_wandb"] = wandb_cfg.get("enabled", False)
    defaults["wandb_project"] = wandb_cfg.get("project", "bioemu-rna")
    defaults["wandb_run_name"] = wandb_cfg.get("run_name")

    # Gaussian Distribution Score (variance prediction) config
    var_cfg = training.get("var", {})
    defaults["var_enabled"] = var_cfg.get("enabled", False)
    defaults["var_lambda_ens"] = var_cfg.get("lambda_ens", 1.0)
    defaults["var_ensemble_k"] = var_cfg.get("ensemble_k", 1)
    
    # RNAFrameFlow style loss config
    defaults["bb_atom_loss_weight"] = training.get("bb_atom_loss_weight", 1.0)
    defaults["bb_atom_scale"] = training.get("bb_atom_scale", 1.0)
    defaults["dist_mat_loss_weight"] = training.get("dist_mat_loss_weight", 1.0)
    defaults["aux_loss_weight"] = training.get("aux_loss_weight", 1.0)
    defaults["aux_loss_t_pass"] = training.get("aux_loss_t_pass", 0.25)
    defaults["t_normalize_clip"] = training.get("t_normalize_clip", 0.9)

    optim = cfg.get("optimizer", {})
    defaults["optimizer"] = optim.get("name")
    defaults["learning_rate"] = optim.get("learning_rate")
    defaults["beta1"] = optim.get("beta1")
    defaults["beta2"] = optim.get("beta2")
    defaults["epsilon"] = optim.get("epsilon")
    defaults["weight_decay"] = optim.get("weight_decay")
    return {k: v for k, v in defaults.items() if v is not None}


def parse_args() -> argparse.Namespace:
    base_parser = argparse.ArgumentParser(add_help=False)
    base_parser.add_argument("--config", type=str, default=None, help="Path to training config YAML.")
    config_args, remaining = base_parser.parse_known_args()

    defaults = {
        "config": config_args.config,
        # Data
        "cluster_data_root": None,
        "train_ratio": 0.7,
        "val_ratio": 0.15,
        "test_ratio": 0.15,
        "split_seed": 42,
        "num_workers": 0,
        "coordinate_scale": 1.0,
        # Model
        "model_config": None,
        "output_dir": None,
        # Training
        "epochs": 1,
        "batch_size": 1,
        "learning_rate": 1e-4,
        "beta1": 0.9,
        "beta2": 0.999,
        "epsilon": 1e-8,
        "weight_decay": 0.0,
        "optimizer": "Adam",
        "grad_clip": 1.0,
        "rotation_loss_weight": 1.0,
        "translation_loss_weight": 1.0,
        "torsion_loss_weight": 1.0,
        "torsion_t_threshold": 0.25,  # Only apply torsion loss when t > this value
        "sigma_eps": 1e-6,
        "t_eps": 1e-3,
        "use_ema": False,
        "ema_decay": 0.995,
        "checkpoint_every": 1000,
        # Validation
        "val_every": 5,
        "val_num_clusters": 5,
        "val_num_samples": 10,
        "val_str": False,
        "val_num_str": 20,
        "sampling_max_t": 0.9,
        # Wandb
        "use_wandb": False,
        "wandb_project": "bioemu-rna",
        "wandb_run_name": None,
        # Gaussian Distribution Score (variance prediction)
        "var_enabled": False,
        "var_lambda_ens": 1.0,
        "var_ensemble_k": 1,
    }

    if config_args.config:
        defaults.update(_config_to_defaults(config_args.config))

    parser = argparse.ArgumentParser(parents=[base_parser], description=__doc__)
    parser.set_defaults(**defaults)
    
    # Data options
    parser.add_argument("--cluster-data-root", type=str, required=False)
    parser.add_argument("--train-ratio", type=float)
    parser.add_argument("--val-ratio", type=float)
    parser.add_argument("--test-ratio", type=float)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--coordinate-scale", type=float)
    
    # Model options
    parser.add_argument("--model-config", type=str)
    parser.add_argument("--output-dir", type=str)
    
    # Training options
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--beta1", type=float)
    parser.add_argument("--beta2", type=float)
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--optimizer", type=str, help="Optimizer name (Adam or AdamW)")
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument("--rotation-loss-weight", type=float)
    parser.add_argument("--translation-loss-weight", type=float)
    parser.add_argument("--torsion-loss-weight", type=float)
    parser.add_argument("--sigma-eps", type=float)
    parser.add_argument("--t-eps", type=float)
    parser.add_argument("--use-ema", action="store_true")
    parser.add_argument("--no-use-ema", dest="use_ema", action="store_false")
    parser.add_argument("--ema-decay", type=float)
    parser.add_argument("--checkpoint-every", type=int)
    
    # Validation options
    parser.add_argument("--val-every", type=int, help="Validate every N epochs (default: 5)")
    parser.add_argument("--val-num-clusters", type=int, help="Number of clusters to sample for validation")
    parser.add_argument("--val-num-samples", type=int, help="Number of samples per cluster for validation")
    parser.add_argument("--val-str", action="store_true", help="Enable single-structure RMSD validation")
    parser.add_argument("--no-val-str", dest="val_str", action="store_false")
    parser.add_argument("--val-num-str", type=int, help="Number of structures for single-structure validation")
    
    # Wandb options
    parser.add_argument("--use-wandb", action="store_true", help="Enable wandb logging")
    parser.add_argument("--no-use-wandb", dest="use_wandb", action="store_false")
    parser.add_argument("--wandb-project", type=str, help="Wandb project name (default: bioemu-rna)")
    parser.add_argument("--wandb-run-name", type=str, help="Wandb run name (default: auto-generated)")
    
    # Gaussian Distribution Score (variance prediction) options
    parser.add_argument("--var-enabled", action="store_true", help="Enable variance prediction (Gaussian distribution score)")
    parser.add_argument("--no-var-enabled", dest="var_enabled", action="store_false")
    parser.add_argument("--var-lambda-ens", type=float, help="Weight for ensemble loss (default: 1.0)")
    parser.add_argument("--var-ensemble-k", type=int, help="Number of structures per sample for ensemble loss (default: 1)")
    
    # Sampling options for validation and training
    parser.add_argument("--sampling-steps", type=int, help="Number of DPM-Solver steps (default: 50)")
    parser.add_argument("--monitor-train-sampling", action="store_true", help="Enable full sampling on last training batch at end of epoch")

    args = parser.parse_args(remaining)

    # Validate required arguments
    if args.cluster_data_root is None:
        parser.error("--cluster-data-root is required")
    if args.model_config is None:
        parser.error("--model-config is required")
    if args.output_dir is None:
        parser.error("--output-dir is required")
    
    return args


if __name__ == "__main__":
    train(parse_args())
