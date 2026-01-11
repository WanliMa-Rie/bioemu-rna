import torch
import logging
import random
import collections
import numpy as np
import argparse
from omegaconf import DictConfig, OmegaConf
from torch_geometric.data.batch import Batch
from torch_geometric.loader import DataLoader

from bioemu.chemgraph import ChemGraph
from bioemu.denoiser import dpm_solver, dpm_solver_preconditioned
from bioemu.training.rna_cluster_dataset import RNAClusterDataset, POS_SCALE
from bioemu.training.evaluation import (
    evaluate_ensemble,
    compute_alignment_rmsd,
)
from bioemu.training.loss import _compute_batch_loss

logger = logging.getLogger(__name__)

def _create_sampling_context(chemgraph: ChemGraph) -> ChemGraph:
    """Create a sampling context from a chemgraph (NaN pos/rot, keep embeddings)."""
    n = len(chemgraph.sequence)
    context = chemgraph.clone()
    context.pos = torch.full((n, 3), float("nan"))
    context.node_orientations = torch.full((n, 3, 3), float("nan"))
    return context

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
        if chemgraph is None:
            continue
        chemgraph = chemgraph.to(device)
        context = _create_sampling_context(chemgraph)
        
        try:
            sampled_pos = sample_structures(score_model, sdes, context, 1, device, max_t=max_t, num_steps=num_steps)
            sampled_pos = sampled_pos * POS_SCALE
            # sampled_pos shape is (1, N, 3), need to squeeze to (N, 3)
            sampled_pos = sampled_pos.squeeze(0)
            
            # Ground truth is stored in nm, scale to Å for RMSD
            gt_pos_backbone = chemgraph.pos.cpu() * POS_SCALE
            rmsd = compute_alignment_rmsd(gt_pos_backbone, sampled_pos.cpu(), chemgraph.residue_mask.cpu())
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
    cfg: DictConfig,
    max_batches: int = 50,
) -> dict[str, float]:
    """Compute validation loss on a subset of validation data."""
    score_model.eval()
    val_stats = collections.defaultdict(float)
    num_batches = 0
    
    for i, clean_batch in enumerate(val_dataloader):
        if i >= max_batches: break
            
        loss, stats, _ = _compute_batch_loss(clean_batch, score_model, sdes, cfg, device)
        
        val_stats["total_loss"] += float(loss.cpu())
        for k, v in stats.items():
            val_stats[k] += v
        num_batches += 1
    
    score_model.train()
    return {f"val_{k}": v / num_batches for k, v in val_stats.items()}
