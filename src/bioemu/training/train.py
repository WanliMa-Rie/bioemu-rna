"""Training script for the BioEmu diffusion score model with validation and wandb logging."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Literal
import random

import numpy as np
import torch
from omegaconf import OmegaConf, DictConfig
from torch_geometric.loader import DataLoader
from tqdm import tqdm

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from bioemu.training.rna_cluster_dataset import RNAClusterDataset
from bioemu.training.loss import _compute_batch_loss
from bioemu.training.utils import (
    instantiate_model,
    collate_fn_filter_none, _collate_fn, _collate_fn_ensemble,
    t_stratified_loss
)
from bioemu.training.validation import (
    validate_loss, validate_sampling, str_validate_sampling
)

logger = logging.getLogger(__name__)


# =============================================================================
# Dataset Creation
# =============================================================================

def _create_dataset(
    cfg: DictConfig,
    split: Literal["train", "val", "test", "all"] = "all",
) -> RNAClusterDataset:
    """Create dataset for the specified split."""
    return RNAClusterDataset(cfg, split=split)


# =============================================================================
# Main training loop
# =============================================================================

def train(cfg: DictConfig) -> None:
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")
    logger.info(f"Training config: batch_size={cfg.training.batch_size}")
    logger.info(f"Data root: {cfg.data.cluster_data_root}")
    logger.info(f"Validation every {OmegaConf.select(cfg, 'training.val_every', default=5)} epochs")
    
    # Gaussian Distribution Score (variance prediction) config
    var_enabled = OmegaConf.select(cfg, "training.var.enabled", default=False)
    var_lambda_ens = OmegaConf.select(cfg, "training.var.lambda_ens", default=1.0)
    if var_enabled:
        logger.info(f"Gaussian Distribution Score ENABLED: lambda_ens={var_lambda_ens}")
    else:
        logger.info("Gaussian Distribution Score: disabled (standard MSE loss)")
    
    # Initialize wandb
    use_wandb = OmegaConf.select(cfg, "wandb.enabled", default=False) and WANDB_AVAILABLE
    if OmegaConf.select(cfg, "wandb.enabled", default=False) and not WANDB_AVAILABLE:
        logger.warning("wandb requested but not installed. Install with: pip install wandb")
    
    if use_wandb:
        run = wandb.init(
            project=OmegaConf.select(cfg, "wandb.project", default="bioemu-rna"),
            name=OmegaConf.select(cfg, "wandb.run_name"),
            config=OmegaConf.to_container(cfg, resolve=True),
        )
        # Define epoch as the x-axis for all metrics
        wandb.define_metric("epoch")
        wandb.define_metric("train/*", step_metric="epoch")
        wandb.define_metric("val/*", step_metric="epoch")
        logger.info(f"wandb initialized: project={OmegaConf.select(cfg, 'wandb.project', default='bioemu-rna')}, run={run.name}")
        logger.info(f"wandb run URL: {run.url}")
    else:
        logger.info(f"wandb disabled (use_wandb={OmegaConf.select(cfg, 'wandb.enabled', default=False)}, WANDB_AVAILABLE={WANDB_AVAILABLE})")


    # Setup datasets
    train_dataset = _create_dataset(cfg, split="train")
    
    # Choose collate function based on ensemble_k
    ensemble_k = OmegaConf.select(cfg, "training.var.ensemble_k", default=1) if var_enabled else 1
    
    # For ensemble mode with K > 1, use _collate_fn_ensemble
    # Use num_workers=0 to avoid multiprocessing issues with complex returns
    if var_enabled and ensemble_k > 1:
        train_collate_fn = _collate_fn_ensemble
        train_num_workers = 0 
        logger.info(f"Ensemble mode: K={ensemble_k} structures per sample, batch_size={cfg.training.batch_size}, num_workers=0")
    else:
        train_collate_fn = _collate_fn
        train_num_workers = OmegaConf.select(cfg, "data.num_workers", default=0)
    
    dataloader = DataLoader(
        train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=train_num_workers,
        collate_fn=train_collate_fn,
    )
    
    # Validation dataset
    val_dataset = _create_dataset(cfg, split="val")
    val_dataloader = None
    if len(val_dataset) > 0:
        val_dataloader = DataLoader(
            val_dataset,
            batch_size=cfg.training.batch_size,
            shuffle=False,
            num_workers=OmegaConf.select(cfg, "data.num_workers", default=0),
            collate_fn=collate_fn_filter_none,
        )
        logger.info(f"Validation set: {len(val_dataset)} structures")

    # Setup model
    model_cfg = OmegaConf.load(Path(cfg.model.config_path))
    score_model, sdes = instantiate_model(model_cfg)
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
                f"Please set 'predict_var: true' in {cfg.model.config_path}"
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
    optimizer_name = str(OmegaConf.select(cfg, "optimizer.name", default="Adam")).lower()
    if optimizer_name == "adamw":
        optimizer_cls = torch.optim.AdamW
    elif optimizer_name == "adam":
        optimizer_cls = torch.optim.Adam
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    optimizer = optimizer_cls(
        score_model.parameters(),
        lr=cfg.optimizer.learning_rate,
        betas=(OmegaConf.select(cfg, "optimizer.beta1", default=0.9), OmegaConf.select(cfg, "optimizer.beta2", default=0.999)),
        eps=OmegaConf.select(cfg, "optimizer.epsilon", default=1e-8),
        weight_decay=OmegaConf.select(cfg, "optimizer.weight_decay", default=0.0),
    )

    # Setup output directory
    output_dir = Path(cfg.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Save the config as yaml
    (output_dir / "training_config.yaml").write_text(OmegaConf.to_yaml(cfg))
    
    # Validation log
    val_log_path = output_dir / "validation_log.json"
    val_history = []

    global_step = 0
    
    # Best checkpoint tracking (lower is better)
    best_rmwd = float('inf')
    best_rmsd = float('inf')  # For single-structure validation mode

    # Training loop
    epochs = cfg.training.epochs
    for epoch in range(epochs):
        epoch_iter = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
        
        # Accumulators for epoch-level statistics
        epoch_loss_sum = 0.0
        epoch_pos_loss_sum = 0.0
        epoch_rot_loss_sum = 0.0
        epoch_bb_atom_loss_sum = 0.0
        epoch_dist_mat_loss_sum = 0.0
        epoch_torsion_loss_sum = 0.0
        epoch_aux_loss_sum = 0.0
        epoch_num_batches = 0
        
        # # Accumulators for stratified loss logging (per-sample t and losses)
        # epoch_t_values = []
        # epoch_batch_pos_loss = []
        # epoch_batch_rot_loss = []
        # epoch_batch_total_loss = []
        
        for batch_idx_in_loader, clean_batch in enumerate(epoch_iter):
            
            # Use unified entry point for loss computation
            optimizer.zero_grad()
            loss, stats, t = _compute_batch_loss(clean_batch, score_model, sdes, cfg, device)

            # Backward pass
            loss.backward()
                
            grad_clip = OmegaConf.select(cfg, "training.grad_clip", default=1.0)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(score_model.parameters(), grad_clip)
            optimizer.step()
                    
            global_step += 1
            epoch_loss_sum += float(loss.detach().cpu())
            epoch_pos_loss_sum += stats.get("pos_loss", 0.0)
            epoch_rot_loss_sum += stats.get("rot_loss", 0.0)
            # epoch_bb_atom_loss_sum += stats.get("bb_atom_loss", 0.0)
            # epoch_dist_mat_loss_sum += stats.get("dist_mat_loss", 0.0)
            # epoch_torsion_loss_sum += stats.get("torsion_loss", 0.0)
            epoch_aux_loss_sum += stats.get("aux_loss", 0.0)
            epoch_num_batches += 1
            epoch_iter.set_postfix(loss=float(loss.detach().cpu()), **stats)
            
        # Prepare epoch-level statistics for logging
        epoch_metrics = {}
        if epoch_num_batches > 0:
            epoch_avg_loss = epoch_loss_sum / epoch_num_batches
            epoch_avg_pos_loss = epoch_pos_loss_sum / epoch_num_batches
            epoch_avg_rot_loss = epoch_rot_loss_sum / epoch_num_batches
            # epoch_avg_bb_atom_loss = epoch_bb_atom_loss_sum / epoch_num_batches
            # epoch_avg_dist_mat_loss = epoch_dist_mat_loss_sum / epoch_num_batches
            # epoch_avg_torsion_loss = epoch_torsion_loss_sum / epoch_num_batches
            epoch_avg_aux_loss = epoch_aux_loss_sum / epoch_num_batches
            epoch_metrics.update({
                "train/loss": epoch_avg_loss,
                "train/pos_loss": epoch_avg_pos_loss,
                "train/rot_loss": epoch_avg_rot_loss,
                # "train/bb_atom_loss": epoch_avg_bb_atom_loss,
                # "train/dist_mat_loss": epoch_avg_dist_mat_loss,
                # "train/torsion_loss": epoch_avg_torsion_loss,
                "train/aux_loss": epoch_avg_aux_loss,
                "epoch": epoch + 1,
            })
            
            # if len(epoch_t_values) > 0:
            #     t_arr = np.array(epoch_t_values)
                
            #     # Stratified total loss
            #     stratified_total = t_stratified_loss(t_arr, np.array(epoch_batch_total_loss), "loss")
            #     for k, v in stratified_total.items():
            #         if not np.isnan(v):
            #             epoch_metrics[f"train/{k}"] = v

        # Validation every N epochs
        val_every = OmegaConf.select(cfg, "training.val_every", default=5)
        if (epoch + 1) % val_every == 0 and val_dataloader is not None:
            logger.info(f"=== Validation at epoch {epoch + 1} ===")
            
            

            # 1. Validation loss
            val_loss_metrics = validate_loss(
                score_model=score_model,
                sdes=sdes,
                val_dataloader=val_dataloader,
                device=device,
                cfg=cfg,
            )
            for k, v in val_loss_metrics.items():
                logger.info(f"  {k}: {v:.6f}")
            
            # 2. Sampling quality metrics
            val_str = OmegaConf.select(cfg, "training.val_str", default=False)
            if val_str:
                # Single-structure RMSD validation mode
                sampling_metrics = str_validate_sampling(
                    score_model=score_model,
                    sdes=sdes,
                    val_dataset=val_dataset,
                    device=device,
                    num_str=OmegaConf.select(cfg, "training.val_num_str", default=20),
                    max_t=OmegaConf.select(cfg, "training.sampling_max_t", default=0.99),
                    sampler_type=OmegaConf.select(cfg, "training.sampler_type", default="dpm"),
                    num_steps=OmegaConf.select(cfg, "training.sampling_steps", default=50),
                )
            else:
                # Ensemble validation mode (RMWD, RMSF, etc.)
                sampling_metrics = validate_sampling(
                    score_model=score_model,
                    sdes=sdes,
                    val_dataset=val_dataset,
                    device=device,
                    num_clusters=OmegaConf.select(cfg, "training.val_num_clusters", default=5),
                    num_samples_per_cluster=OmegaConf.select(cfg, "training.val_num_samples", default=10),
                    max_t=OmegaConf.select(cfg, "training.sampling_max_t", default=0.99),
                    sampler_type=OmegaConf.select(cfg, "training.sampler_type", default="dpm"),
                    num_steps=OmegaConf.select(cfg, "training.sampling_steps", default=50),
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
            if val_str:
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

def parse_args() -> DictConfig:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=str, required=True, help="Path to training config YAML.")
    args = parser.parse_args()
    conf = OmegaConf.load(args.config)
    return conf


if __name__ == "__main__":
    train(parse_args())
