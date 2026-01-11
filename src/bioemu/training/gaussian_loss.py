"""Riemannian Score Matching Loss (Decoupled Position/Orientation)

This module implements the loss function for Riemannian score matching on RNA ensembles.
The key insight is the Decoupled Strategy:
- Orientation (SO(3)): Standard Euclidean Score Matching (isotropic, no covariance)
- Position (R³): Riemannian NLL with Kronecker-factorized covariance

Loss is computed following BioEmu SCALED SCORE convention:
- Position: SCALED SCORE = -(x_t - α*x_0)/σ_t = -ε as target (model learns scaled score directly)
- get_score divides by σ to return TRUE SCORE for sampler
- Rotation: divided by score_scaling² (following SO(3)-SDE)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch


def build_cholesky_3x3(L_params: torch.Tensor) -> torch.Tensor:
    """Build 3x3 lower triangular Cholesky matrices from 6-dim parameter vectors.
    
    The 6 parameters fill the lower triangular part:
        [[p0,  0,  0],
         [p1, p2,  0],
         [p3, p4, p5]]
    
    Diagonal elements use softplus to ensure positivity.
    """
    *batch_dims, _ = L_params.shape
    L = torch.zeros(*batch_dims, 3, 3, device=L_params.device, dtype=L_params.dtype)
    
    L[..., 0, 0] = F.softplus(L_params[..., 0]) + 1e-4
    L[..., 1, 0] = L_params[..., 1]
    L[..., 1, 1] = F.softplus(L_params[..., 2]) + 1e-4
    L[..., 2, 0] = L_params[..., 3]
    L[..., 2, 1] = L_params[..., 4]
    L[..., 2, 2] = F.softplus(L_params[..., 5]) + 1e-4
    
    return L


def local_whitening(delta: torch.Tensor, L_local: torch.Tensor) -> torch.Tensor:
    """Local whitening: y = L_local^{-1} @ delta for each residue."""
    y = torch.linalg.solve_triangular(
        L_local, 
        delta.unsqueeze(-1), 
        upper=False
    )
    return y.squeeze(-1)


def global_whitening(y: torch.Tensor, U_global: torch.Tensor) -> torch.Tensor:
    """Global whitening: z = (U_global^{-1} ⊗ I_3) @ y"""
    z = torch.linalg.solve_triangular(
        U_global,
        y,
        upper=False
    )
    return z


def compute_log_det_pos(L_local: torch.Tensor, U_global: torch.Tensor, 
                        mask: torch.Tensor) -> torch.Tensor:
    """Compute log|Σ_pos| for position covariance.
    
    log|Σ| = 2 * Σ log(L_ii) + 6 * Σ log(U_ii)
    """
    L_diag = L_local.diagonal(dim1=-2, dim2=-1)
    L_log_diag = L_diag.log()
    L_log_diag_masked = L_log_diag * mask.unsqueeze(-1)
    log_det_local = 2 * L_log_diag_masked.sum(dim=(-1, -2))
    
    U_diag = U_global.diagonal(dim1=-2, dim2=-1)
    U_log_diag = U_diag.log()
    U_log_diag_masked = U_log_diag * mask
    log_det_global = 6 * U_log_diag_masked.sum(dim=-1)
    
    return log_det_local + log_det_global


def ensure_spd(C: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Ensure matrix is symmetric positive definite."""
    N = C.shape[-1]
    return C + eps * torch.eye(N, device=C.device, dtype=C.dtype)


def compute_whitened_residual(
    delta_pos: torch.Tensor,
    L_local: torch.Tensor, 
    U_global: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute whitened residual z = U^{-1} L^{-1} delta."""
    y = local_whitening(delta_pos, L_local)
    z = global_whitening(y, U_global)
    
    z_masked = z * mask.unsqueeze(-1)
    z_sq = (z_masked ** 2).sum(dim=(-1, -2))
    valid_count = mask.sum(dim=-1) + 1e-8
    z_sq_norm = z_sq / valid_count
    
    return z, z_sq_norm


def riemannian_score_matching_loss(
    *,
    # Predictions
    pred_score_pos: torch.Tensor,      # [N, 3] predicted position score
    pred_score_rot: torch.Tensor,      # [N, 3] predicted rotation score  
    # Targets
    target_score_pos: torch.Tensor,    # [N, 3] anchor target position score
    target_score_rot: torch.Tensor,    # [N, 3] anchor target rotation score
    # Variance parameters
    L_local_params: torch.Tensor,      # [N, 6] Cholesky params (sparse)
    C_global: torch.Tensor,            # [B, L, L] correlation matrix (dense)
    # Batch info
    batch_idx: torch.Tensor,           # [N,] batch indices
    mask: torch.Tensor,                # [N,] residue mask
    dense_mask: torch.Tensor,          # [B, L] dense mask
    t: torch.Tensor,                   # [B,] diffusion timestep per batch
    # SDE info for correct scaling (CRITICAL!)
    sigma_t: torch.Tensor,             # [N,] position noise std (for σ_t² weighting)
    score_scaling: torch.Tensor,       # [N,] rotation score scaling (for division)
    # Hyperparameters
    rotation_weight: float = 1.0,
    position_weight: float = 1.0,
    lambda_ens: float = 1.0,
    # Optional ensemble targets (position only, rotation uses anchor)
    ensemble_targets_pos: list = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Riemannian score matching loss with SCALED SCORE convention.
    
    Position Loss (BioEmu scaled score convention - no σ² weighting needed):
        L_pos = 0.5 * ||z||² + λ_t * log|Σ|
        
    Rotation Loss (SAME as standard score_matching_loss):
        L_rot = ||s_rot - s_rot_target||² / score_scaling²
    
    Total Loss:
        L = L_pos + rotation_weight * L_rot
    """
    device = pred_score_pos.device
    dtype = pred_score_pos.dtype
    
    # =========================================================================
    # Step 1: Convert sparse to dense format
    # =========================================================================
    pred_pos_dense, _ = to_dense_batch(pred_score_pos, batch_idx)  # [B, L, 3]
    L_params_dense, _ = to_dense_batch(L_local_params, batch_idx)  # [B, L, 6]
    sigma_t_dense, _ = to_dense_batch(sigma_t.unsqueeze(-1), batch_idx)  # [B, L, 1]
    mask_dense = dense_mask.float()
    
    B, L, _ = pred_pos_dense.shape
    
    # =========================================================================
    # Step 2: Build local Cholesky factors (3x3)
    # =========================================================================
    L_local = build_cholesky_3x3(L_params_dense)
    
    # =========================================================================
    # Step 3: Build global Cholesky (with numerical stability)
    # =========================================================================
    C_global_spd = ensure_spd(C_global, eps=0.01)
    
    U_global = None
    for reg_factor in [0.0, 0.1, 0.5, 1.0]:
        try:
            C_reg = C_global_spd + reg_factor * torch.eye(L, device=device, dtype=dtype)
            U_global = torch.linalg.cholesky(C_reg)
            break
        except RuntimeError:
            continue
    
    if U_global is None:
        U_global = torch.eye(L, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
    
    valid_per_batch = mask_dense.sum(dim=-1)
    
    # =========================================================================
    # Step 4: Compute Position Loss (Riemannian NLL)
    # =========================================================================
    use_ensemble = (ensemble_targets_pos is not None and 
                    len(ensemble_targets_pos) > 0)
    
    if use_ensemble:
        # Ensemble NLL: -log[(1/K) * Σ_k exp(-0.5 * ||z_k||²)]
        K = len(ensemble_targets_pos)
        neg_half_z_sq_list = []
        
        for k in range(K):
            k_target_pos_dense, _ = to_dense_batch(ensemble_targets_pos[k], batch_idx)
            delta_pos_k = pred_pos_dense - k_target_pos_dense
            _, z_sq_k = compute_whitened_residual(delta_pos_k, L_local, U_global, mask_dense)
            neg_half_z_sq_list.append(-0.5 * z_sq_k)
        
        neg_half_z_sq = torch.stack(neg_half_z_sq_list, dim=0)
        log_sum_exp = torch.logsumexp(neg_half_z_sq, dim=0)
        pos_mahal = -log_sum_exp + torch.log(torch.tensor(K, device=device, dtype=dtype))
    else:
        # Anchor-only Mahalanobis
        target_pos_dense, _ = to_dense_batch(target_score_pos, batch_idx)
        delta_pos = pred_pos_dense - target_pos_dense
        _, z_sq_anchor = compute_whitened_residual(delta_pos, L_local, U_global, mask_dense)
        pos_mahal = 0.5 * z_sq_anchor
    
    # Log-determinant regularization
    log_det = compute_log_det_pos(L_local, U_global, mask_dense)
    log_det_per_batch = 0.5 * log_det / (valid_per_batch + 1e-8)
    
    # Time-dependent weight: λ(t) = λ_ens * (1 - t)
    lambda_t = lambda_ens * (1.0 - t)
    
    # Position loss per batch (SCALED SCORE - no additional weighting needed)
    # Scaled score = -ε is naturally bounded, so no σ² weighting required
    pos_loss_per_batch = pos_mahal + lambda_t * log_det_per_batch
    
    # =========================================================================
    # Step 5: Compute Rotation Loss (Standard MSE with score_scaling)
    # =========================================================================
    rot_error = (pred_score_rot - target_score_rot) ** 2  # [N, 3]
    rot_error_sum = rot_error.sum(dim=-1)  # [N,]
    rot_error_scaled = rot_error_sum / (score_scaling ** 2 + 1e-8)  # [N,]
    
    # Apply mask
    rot_error_masked = torch.where(mask > 0, rot_error_scaled, torch.zeros_like(rot_error_scaled))
    
    # Aggregate per batch
    rot_loss_per_batch = torch.zeros(B, device=device, dtype=dtype)
    for b in range(B):
        b_mask = (batch_idx == b)
        b_valid = mask[b_mask].sum()
        if b_valid > 0:
            rot_loss_per_batch[b] = rot_error_masked[b_mask].sum() / b_valid
    
    # =========================================================================
    # Step 6: Combine losses
    # =========================================================================
    total_loss_per_batch = position_weight * pos_loss_per_batch + rotation_weight * rot_loss_per_batch
    
    total_loss = total_loss_per_batch.mean()
    pos_loss = pos_loss_per_batch.mean()
    rot_loss = rot_loss_per_batch.mean()
    mahal_loss = pos_mahal.mean()
    log_det_loss = log_det_per_batch.mean()
    
    stats = {
        "pos_loss": float(pos_loss.detach().cpu()),
        "rot_loss": float(rot_loss.detach().cpu()),
        "mahal_loss": float(mahal_loss.detach().cpu()),
        "log_det_loss": float(log_det_loss.detach().cpu()),
    }
    if use_ensemble:
        stats["ensemble_k"] = K
    
    return total_loss, stats


# Legacy alias
gaussian_score_matching_loss = riemannian_score_matching_loss
