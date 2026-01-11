
import os
import sys
import torch
import hydra
import logging
import numpy as np
import random
import yaml
from pathlib import Path
from omegaconf import OmegaConf
from bioemu.sde_lib import SDE
from bioemu.training.rna_cluster_dataset import RNAClusterDataset
from bioemu.training.train_diffusion import sample_structures
from bioemu.chemgraph import ChemGraph
from bioemu.models import DiGConditionalScoreModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def compute_center_of_mass(pos):
    """Compute center of mass of a set of coordinates, ignoring NaNs."""
    mask = torch.isfinite(pos).all(dim=-1)
    if mask.sum() == 0:
        return torch.zeros(3, device=pos.device)
    pos = pos[mask]
    return torch.mean(pos, dim=0)

def compute_radius_of_gyration(pos):
    """Compute radius of gyration, ignoring NaNs."""
    mask = torch.isfinite(pos).all(dim=-1)
    if mask.sum() == 0:
        return float('nan')
    pos = pos[mask]
    center = compute_center_of_mass(pos)
    diff = pos - center
    rg_sq = torch.mean(torch.sum(diff**2, dim=1))
    return torch.sqrt(rg_sq)

def load_model_from_checkpoint(
    ckpt_path: str | Path,
    model_config_path: str | Path,
) -> torch.nn.Module:
    """Load score model from checkpoint and config (adapted from sample_and_visualize.py)."""
    
    with open(model_config_path) as f:
        model_config = yaml.safe_load(f)
    
    logger.info(f"Loading checkpoint from {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu")
    
    # Handle different checkpoint formats
    state_dict = None
    if isinstance(ckpt, dict):
        if "ema" in ckpt and ckpt["ema"] is not None:
            ema_data = ckpt["ema"]
            if isinstance(ema_data, dict) and "shadow" in ema_data:
                state_dict = ema_data["shadow"]
                logger.info("Using EMA shadow weights")
            else:
                state_dict = ema_data
                logger.info("Using EMA weights")
        elif "model" in ckpt:
            state_dict = ckpt["model"]
            logger.info("Using model state dict")
        elif "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "ema_model_state_dict" in ckpt:
            state_dict = ckpt["ema_model_state_dict"]
            logger.info("Using EMA model state dict")
        else:
            state_dict = ckpt
    else:
        state_dict = ckpt
    
    # Auto-detect predict_var from checkpoint
    has_var_layers = any("fc_L_local" in k or "fc_C_global" in k for k in state_dict.keys())
    if not has_var_layers:
        logger.info("Checkpoint trained without variance prediction, setting predict_var=False")
        model_config["score_model"]["predict_var"] = False
    
    score_model = hydra.utils.instantiate(model_config["score_model"])
    
    # Use strict=False to handle missing buffers
    missing, unexpected = score_model.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning(f"Missing keys: {missing}")
    if unexpected:
        logger.warning(f"Unexpected keys: {unexpected}")
    
    return score_model

def load_sdes(model_config_path: str | Path) -> dict[str, SDE]:
    """Instantiate SDEs from config."""
    with open(model_config_path) as f:
        sdes_config = yaml.safe_load(f)["sdes"]
    return hydra.utils.instantiate(sdes_config)

def main():
    if len(sys.argv) < 2:
        print("Usage: python src/bioemu/diagnose_sampling.py <model_checkpoint_path> [config_path]")
        sys.exit(1)
    
    model_path = Path(sys.argv[1])
    config_path = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("config/training/config.yaml")
    
    # Try to resolve model config path
    # Usually config/training/model_config.yaml relative to project root
    model_config_path = Path("config/training/model_config.yaml")
    if not model_config_path.exists():
         # Try seeing if it's defined in the main config
         if config_path.exists():
             mc = OmegaConf.load(config_path)
             if 'model' in mc and 'config_path' in mc.model:
                 model_config_path = Path(mc.model.config_path)
    
    if not model_config_path.exists():
         logger.error(f"Model config not found at {model_config_path}")
         sys.exit(1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load Config (Main Training Config for Data settings)
    logger.info(f"Loading training config from {config_path}")
    if config_path.exists():
        config = OmegaConf.load(config_path)
        data_root = config.data.cluster_data_root
        ensemble_mode = config.data.ensemble
    else:
        # Fallback defaults if config not found
        logger.warning("Config file not found, using defaults.")
        data_root = "/projects/u5cs/wanli/rna_cluster_data"
        ensemble_mode = True

    # Load Model & SDEs
    score_model = load_model_from_checkpoint(model_path, model_config_path)
    score_model = score_model.to(device)
    score_model.eval()
    
    sdes = load_sdes(model_config_path)
    for name, sde in sdes.items():
        if hasattr(sde, 'to'):
             sdes[name] = sde.to(device)

    # Load Validation Dataset
    logger.info("Loading validation dataset...")
    val_dataset = RNAClusterDataset(
        data_root=data_root,
        split='val',
        representative_only=not ensemble_mode,
        ensemble_k=1,
    )
    logger.info(f"Validation dataset size: {len(val_dataset)}")
    
    # Select Clusters
    num_clusters = 5
    cluster_ids = list(set(r.cluster_id for r in val_dataset.records))
    selected_clusters = random.sample(cluster_ids, min(num_clusters, len(cluster_ids)))
    
    logger.info(f"Selected clusters: {selected_clusters}")
    
    output_dir = Path("debug_sampling_output")
    output_dir.mkdir(exist_ok=True)
    
    for cluster_id in selected_clusters:
        logger.info(f"=== Processing Cluster {cluster_id} ===")
        cluster_records = [r for r in val_dataset.records if r.cluster_id == cluster_id]
        
        # Get Ground Truth Stats
        gt_positions = []
        for r in cluster_records:
            chemgraph = val_dataset._process_record(r)
            if chemgraph is not None:
                gt_positions.append(chemgraph.pos)
        
        gt_positions_tensor = torch.cat(gt_positions, dim=0)
        
        # Filter NaNs for stats
        mask = torch.isfinite(gt_positions_tensor).all(dim=-1)
        valid_pos = gt_positions_tensor[mask]
        
        if valid_pos.shape[0] > 0:
            gt_std = torch.std(valid_pos).item()
            gt_rg = compute_radius_of_gyration(valid_pos).item()
            gt_min = torch.min(valid_pos).item()
            gt_max = torch.max(valid_pos).item()
        else:
            gt_std, gt_rg, gt_min, gt_max = float('nan'), float('nan'), float('nan'), float('nan')
        
        logger.info(f"GT Stats: Std={gt_std:.2f}, Rg={gt_rg:.2f}, Range=[{gt_min:.2f}, {gt_max:.2f}]")
        
        # Sample
        # Use first record as context template
        context_record = cluster_records[0]
        context_chemgraph = val_dataset._process_record(context_record)
        
        # Prepare context (mask positions/orientations)
        context = context_chemgraph.replace(
            pos=torch.full_like(context_chemgraph.pos, float('nan')),
            node_orientations=torch.full_like(context_chemgraph.node_orientations, float('nan'))
        )
        if hasattr(context, 'pos_is_known'):
             context.pos_is_known = torch.zeros_like(context.pos_is_known).bool()

        num_samples = 5
        logger.info(f"Sampling {num_samples} structures...")
        
        try:
            samples_pos, samples_rot = sample_structures(
                score_model=score_model,
                sdes=sdes,
                context=context,
                num_samples=num_samples,
                device=device,
                sampler_type='dpm', # Use standard DPM solver
                max_t=0.8, # Safe Cosine schedule max_t to verify scaling fix 
            )
        except Exception as e:
            logger.error(f"Sampling failed: {e}")
            import traceback
            traceback.print_exc()
            continue

        # Compute Sample Stats
        flat_samples = samples_pos.reshape(-1, 3)
        sample_std = torch.std(flat_samples).item()
        sample_rg = compute_radius_of_gyration(flat_samples).item()
        sample_min = torch.min(flat_samples).item()
        sample_max = torch.max(flat_samples).item()
        
        logger.info(f"Sample Stats: Std={sample_std:.2f}, Rg={sample_rg:.2f}, Range=[{sample_min:.2f}, {sample_max:.2f}]")
        
        ratio_std = sample_std / (gt_std + 1e-6)
        logger.info(f"Ratio (Sample/GT): Std={ratio_std:.2f}")

        if abs(ratio_std - 1.0) > 0.3:
             logger.warning("MISMATCH: Sampled metrics deviate from GT.")
        else:
             logger.info("MATCH: Sampled metrics align with GT.")

        print("-" * 50)

if __name__ == "__main__":
    main()
