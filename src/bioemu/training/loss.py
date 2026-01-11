import torch
import torch.nn.functional as F
import argparse
import random
from omegaconf import DictConfig, OmegaConf
from torch_geometric.utils import to_dense_batch

from bioemu.so3_sde import rot_vf
from bioemu.training.gaussian_loss import riemannian_score_matching_loss
from bioemu.rna_backbone.data.all_atom import to_atom37_rna

# Constants for RNA backbone
NUM_TORSIONS = 8  # 8 torsion angles for RNA
BB_ATOM_IDX = [2, 3, 6]  # C3', C4', O4' in atom37 format
NUM_BB_ATOMS = len(BB_ATOM_IDX)  # 3 backbone atoms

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

def _compute_torsion_loss(pred_torsions, gt_torsions, mask):
    """Compute MSE loss for torsion angles (sin, cos)."""
    # pred_torsions: [B, L, 8, 2] or similar (depends on dense/sparse)
    # If sparse input [N, 8, 2]
    
    # Simple MSE on (sin, cos)
    diff = (pred_torsions - gt_torsions) ** 2
    # Ensure mask shape matches
    if mask.dim() == 1:
        # Sparse mask [N]
        loss = (diff.sum(dim=(-1, -2)) * mask).sum() / (mask.sum() * 8 + 1e-10)
    else:
        # Dense mask [B, L]
        loss = (diff.sum(dim=(-1, -2)) * mask).sum() / (mask.sum() * 8 + 1e-10)
        
    return loss

def _score_matching_loss(
    *,
    clean_batch,
    noisy_batch,
    sdes: dict[str, torch.nn.Module],
    t: torch.Tensor,
    score_model: torch.nn.Module,
    sigma_eps: float,
    rotation_weight: float = 1.0,           
    position_weight: float = 1.0,           
    torsion_weight: float = 1.0,            
    bb_atom_loss_weight: float = 1.0,       
    dist_mat_loss_weight: float = 1.0,      
    aux_loss_weight: float = 1.0,           
    aux_loss_threshold: float = 0.25,       
    bb_atom_scale: float = 0.1,             
    sc_pos: torch.Tensor | None = None,     
    t_normalize_clip: float = 0.9,       
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute score-matching loss using Dense Batch format."""
    
    batch_idx = clean_batch.batch   # [N,]
    batch_size = t.shape[0]
    node_times = t[batch_idx]   # [N,]
    device = t.device

    # ================== GROUND TRUTH COMPUTATION ==================
    alpha_t, sigma_t = sdes["pos"].mean_coeff_and_std(
        x=clean_batch.pos, t=node_times, batch_idx=None
    )   
    gt_pos_score = -(noisy_batch.pos - alpha_t * clean_batch.pos) / (sigma_t + sigma_eps)

    # Rotation score computation (Pure Forward Strategy)
    # Transpose Inverse (Dataset) to Forward
    # clean_rot_fwd = clean_batch.node_orientations.transpose(-1, -2)
    # noisy_rot_fwd = noisy_batch.node_orientations.transpose(-1, -2)
    
    # gt_rot_vf = rot_vf(clean_rot_fwd, noisy_rot_fwd)  # [N, 3]
    gt_rot_vf = rot_vf(clean_batch.node_orientations, noisy_batch.node_orientations)
    gt_rot_score = sdes["node_orientations"].compute_score(
        rotation_vectors=gt_rot_vf, t=node_times, batch_idx=batch_idx
    )  # [N, 3]

    gt_torsion = clean_batch.torsion_angles_sin_cos  # [N, 8, 2]
    gt_torsion_mask = clean_batch.torsion_angles_mask  # [N, 8]
    mask = getattr(clean_batch, "residue_mask", None)


    # ================== MODEL PREDICTION ==================
    model_output = score_model(noisy_batch, t, sc_pos=sc_pos)
    pred_x0_pos = model_output["x0_pos"]  # [N, 3]
    # Model outputs Inverse (Global->Local). Transpose to Forward (Local->Global) for loss.
    pred_x0_rot = model_output["x0_rot"]  # [N, 3, 3]
    pred_torsion = model_output.get("torsion_angles")  # [N, 8, 2] or None

    # Predicted rotation score
    pred_rot_vf = rot_vf(pred_x0_rot, noisy_batch.node_orientations)  # [N, 3]
    pred_rot_score = sdes["node_orientations"].compute_score(
        rotation_vectors=pred_rot_vf,
        t=node_times,
        batch_idx=batch_idx,
    )  # [N, 3]

    # Get rotation score scaling - shape [B] (one value per batch sample)
    # Note: t is [B], so we get [B] scaling values
    rot_score_scaling = sdes["node_orientations"].get_score_scaling(t, batch_idx=None)  # [B]


    # ================== CONVERT TO DENSE BATCH ==================
    
    sparse_map = {
        "gt_pos_score": gt_pos_score, "pred_x0_pos": pred_x0_pos, 
        "gt_rot_score": gt_rot_score, "pred_rot_score": pred_rot_score,
        "mask": mask.float(), "clean_pos": clean_batch.pos, 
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
            
    loss_mask = d["mask"] * dense_mask.float()  # [B, L]
    num_res = loss_mask.sum(dim=-1)  # [B,]


    norm_scale = 1 - torch.min(t, torch.tensor(t_normalize_clip, device=t.device))
    norm_scale = norm_scale.view(-1, 1, 1, 1)  # [B, 1, 1, 1] for atom loss

    # ================== POSITION LOSS ==================
    pos_x0_mse = ((d["clean_pos"] - d["pred_x0_pos"]) ** 2).sum(dim=-1) * loss_mask  # [B, L]
    pos_x0_loss = (pos_x0_mse.sum(dim=-1) / (num_res + 1e-10))  # [B,]

    # ================== ROTATION LOSS ==================

    rot_x0_mse = ((d["clean_rot"] - d["pred_x0_rot"]) ** 2).sum(dim=(-1, -2)) * loss_mask  # [B, L]
    rot_x0_loss = (rot_x0_mse.sum(dim=-1) / (num_res + 1e-10))  # [B,]
    rot_loss = rot_x0_loss


    # rot_score_scaling = rot_score_scaling.view(-1, 1, 1)    
    
    # rot_mse = (d["gt_rot_score"] - d["pred_rot_score"]) ** 2 * loss_mask[..., None]  # [B, L, 3]
    # rot_loss_without_scaling = torch.sum(rot_mse, dim=(-1, -2)) / (num_res + 1e-10)  # [B,]
    # rot_loss = torch.sum(
    #     rot_mse / (rot_score_scaling ** 2 + 1e-4),
    #     dim=(-1, -2)
    # ) / (num_res + 1e-10)  # [B,]
    # rot_loss *= rotation_weight
    
    
    # ================== TORSION LOSS ==================
    torsion_diff = (d["gt_torsion"] - d["pred_torsion"]) ** 2
    torsion_loss = (torch.sum(torsion_diff.view(batch_size, -1, NUM_TORSIONS * 2), dim=-1) * loss_mask).sum(dim=-1) / (num_res * NUM_TORSIONS + 1e-10)
        
    # ================== BB ATOM LOSS ==================
    is_na_residue_mask = torch.ones_like(loss_mask).bool()
    pred_all_atoms = to_atom37_rna(d["pred_x0_pos"], d["pred_x0_rot"], is_na_residue_mask, torsions=d["pred_torsion"].view(batch_size, -1, NUM_TORSIONS * 2))
    gt_all_atoms = to_atom37_rna(d["clean_pos"], d["clean_rot"], is_na_residue_mask, torsions=d["gt_torsion"].view(batch_size, -1, NUM_TORSIONS * 2))
    
    pred_bb = pred_all_atoms[:, :, BB_ATOM_IDX, :] * bb_atom_scale / norm_scale
    gt_bb = gt_all_atoms[:, :, BB_ATOM_IDX, :] * bb_atom_scale / norm_scale
    
    bb_atom_loss = ((gt_bb - pred_bb)**2).sum(dim=(-1, -2)) * loss_mask
    bb_atom_loss = bb_atom_loss.sum(dim=-1) / (num_res * NUM_BB_ATOMS + 1e-10)

    # ================== DISTANCE MATRIX LOSS ==================
    B, L_res = gt_bb.shape[0], gt_bb.shape[1]
    gt_flat = gt_bb.view(B, L_res * NUM_BB_ATOMS, 3)
    pred_flat = pred_bb.view(B, L_res * NUM_BB_ATOMS, 3)
    
    mask_flat = loss_mask.unsqueeze(-1).expand(-1, -1, NUM_BB_ATOMS).reshape(B, -1)
    pair_mask = mask_flat.unsqueeze(2) * mask_flat.unsqueeze(1)
    pair_mask = pair_mask * (~torch.eye(gt_flat.shape[1], device=device).bool().unsqueeze(0))
    
    dist_mse = (torch.cdist(gt_flat, gt_flat) - torch.cdist(pred_flat, pred_flat))**2
    dist_mat_loss = (dist_mse * pair_mask).sum(dim=(1,2)) / (pair_mask.sum(dim=(1,2)) + 1e-10)

    # ================== COMBINE LOSSES ==================
    aux_mask = (t > aux_loss_threshold).float()
    aux_loss = bb_atom_loss * bb_atom_loss_weight + dist_mat_loss * dist_mat_loss_weight + torsion_loss * torsion_weight
    final_loss = pos_x0_loss * position_weight + rot_loss * rotation_weight + aux_loss * aux_loss_weight * aux_mask
    
    stats = {
        "pos_loss": pos_x0_loss.mean().detach().item(), 
        "rot_loss": rot_loss.mean().detach().item(),
        # "bb_atom_loss": bb_atom_loss.mean().detach().item(), 
        # "dist_mat_loss": dist_mat_loss.mean().detach().item(),
        # "torsion_loss": torsion_loss.mean().detach().item(),
        "aux_loss": aux_loss.mean().detach().item()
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
#     ensemble_batches: list = None,
#     torsion_weight: float = 1.0,
# ) -> tuple[torch.Tensor, dict[str, float]]:
#     """Compute score-matching loss with Riemannian modeling (Decoupled Position/Orientation)."""
#     batch_idx = clean_batch.batch   # [N,]
#     node_times = t[batch_idx]   # [N,]
    
#     alpha_t, sigma_t = sdes["pos"].mean_coeff_and_std(
#         x=clean_batch.pos, t=node_times, batch_idx=batch_idx
#     )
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

#     model_output = score_model(noisy_batch, t)
#     pred_x0_pos = model_output["x0_pos"]  # [N, 3]
#     pred_x0_rot = model_output["x0_rot"]  # [N, 3, 3]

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
    
#     if "L_local_params" not in predicted or "C_global" not in predicted:
#         raise ValueError("Model must predict variance (L_local_params, C_global) when var_enabled=True.")
    
#     score_scaling = sdes["node_orientations"].get_score_scaling(node_times, batch_idx=batch_idx)  # [N,]
    
#     if sigma_t.dim() > 1:
#         sigma_t_flat = sigma_t[:, 0]
#     else:
#         sigma_t_flat = sigma_t  # [N,]
    
#     if ensemble_batches is not None and len(ensemble_batches) > 1:
#         all_target_pos = []
#         for k_batch in ensemble_batches:
#             if k_batch is None:
#                 continue
#             k_alpha_t, k_sigma_t = sdes["pos"].mean_coeff_and_std(
#                 x=k_batch.pos, t=node_times, batch_idx=batch_idx
#             )
#             if k_sigma_t.dim() > 1:
#                 k_sigma_t_flat = k_sigma_t[:, 0]
#             else:
#                 k_sigma_t_flat = k_sigma_t
#             k_target_pos = -(noisy_batch.pos - k_alpha_t * k_batch.pos) / (k_sigma_t_flat.unsqueeze(-1) + sigma_eps)
#             all_target_pos.append(k_target_pos)
        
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
#             sigma_t=sigma_t_flat,
#             score_scaling=score_scaling,
#             rotation_weight=rotation_weight,
#             position_weight=position_weight,
#             lambda_ens=lambda_ens,
#             ensemble_targets_pos=all_target_pos,
#         )
#     else:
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
#             sigma_t=sigma_t_flat,
#             score_scaling=score_scaling,
#             rotation_weight=rotation_weight,
#             position_weight=position_weight,
#             lambda_ens=lambda_ens,
#         )
    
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
#     return var_loss, var_stats

def _compute_batch_loss(
    clean_batch,
    score_model: torch.nn.Module,
    sdes: dict[str, torch.nn.Module],
    cfg: DictConfig,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    """Unified entry point for both training and validation loss computation."""
    ensemble_batches = None
    if isinstance(clean_batch, list):
        ensemble_batches = [b.to(device) if b is not None else None for b in clean_batch]
        clean_batch = ensemble_batches[0]
    else:
        clean_batch = clean_batch.to(device)

    batch_size = clean_batch.num_graphs
    t_eps = OmegaConf.select(cfg, "training.t_eps", default=1e-3)
    t = torch.rand(batch_size, device=device) * (1.0 - t_eps) + t_eps
    noisy_batch, _ = _add_noise(clean_batch, sdes=sdes, t=t)


    var_enabled = OmegaConf.select(cfg, "training.var.enabled", default=False)
    if var_enabled:
        # Gaussian score matching loss (variance prediction mode) - 当前已注释掉
        raise NotImplementedError(
            "Gaussian score matching loss (_gaussian_score_matching_loss) is currently disabled. "
            "Please set training.var.enabled=false in the config."
        )
    else:
        loss, stats = _score_matching_loss(
            clean_batch=clean_batch,
            noisy_batch=noisy_batch,
            sdes=sdes,
            t=t,
            score_model=score_model,
            sigma_eps=OmegaConf.select(cfg, "training.sigma_eps", default=1e-6),
            rotation_weight=OmegaConf.select(cfg, "training.rotation_loss_weight", default=1.0),
            position_weight=OmegaConf.select(cfg, "training.translation_loss_weight", default=1.0),
            torsion_weight=OmegaConf.select(cfg, "training.torsion_loss_weight", default=1.0),
            bb_atom_loss_weight=OmegaConf.select(cfg, "training.bb_atom_loss_weight", default=1.0),
            dist_mat_loss_weight=OmegaConf.select(cfg, "training.dist_mat_loss_weight", default=1.0),
            aux_loss_weight=OmegaConf.select(cfg, "training.aux_loss_weight", default=1.0),
            aux_loss_threshold=OmegaConf.select(cfg, "training.aux_loss_threshold", default=0.25),
            bb_atom_scale=OmegaConf.select(cfg, "training.bb_atom_scale", default=0.1),
            t_normalize_clip=OmegaConf.select(cfg, "training.t_normalize_clip", default=0.9),
        )
    return loss, stats, t

def _compute_se3_distance(pos1, rot1, mask1, pos2, rot2, mask2, rotation_weight=1.0):
    """Compute pairwise SE(3) distance between two structures."""
    finite_mask1 = torch.isfinite(pos1).all(dim=-1) & torch.isfinite(rot1.view(-1, 9)).all(dim=-1).view(pos1.shape[0])
    finite_mask2 = torch.isfinite(pos2).all(dim=-1) & torch.isfinite(rot2.view(-1, 9)).all(dim=-1).view(pos2.shape[0])
    mask = mask1 * mask2 * finite_mask1.float() * finite_mask2.float()
    valid_count = mask.sum()
    
    if valid_count < 1e-4:
        return (pos1.sum() * 0.0) + (rot1.sum() * 0.0)
        
    pos1_safe = torch.where(torch.isfinite(pos1), pos1, torch.zeros_like(pos1))
    pos2_safe = torch.where(torch.isfinite(pos2), pos2, torch.zeros_like(pos2))
    rot1_safe = torch.where(torch.isfinite(rot1), rot1, torch.eye(3, device=rot1.device).unsqueeze(0).expand_as(rot1))
    rot2_safe = torch.where(torch.isfinite(rot2), rot2, torch.eye(3, device=rot2.device).unsqueeze(0).expand_as(rot2))
    
    diff_pos = pos1_safe - pos2_safe
    dist_sq_per_res = (diff_pos**2).sum(dim=-1)
    dist_pos = (dist_sq_per_res * mask).sum() / valid_count
    
    R_rel = torch.bmm(rot1_safe, rot2_safe.transpose(-1, -2)) 
    trace = R_rel.diagonal(dim1=-2, dim2=-1).sum(-1) 
    
    dist_rot_per_res = 6.0 - 2.0 * trace
    dist_rot = (dist_rot_per_res * mask).sum() / valid_count
    
    return dist_pos + rotation_weight * dist_rot
