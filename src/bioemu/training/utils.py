import torch
import numpy as np
import logging
import random
from pathlib import Path
from omegaconf import OmegaConf, DictConfig
import hydra
from torch_geometric.data.batch import Batch
from torch_geometric.loader.dataloader import Collater

logger = logging.getLogger(__name__)

def t_stratified_loss(
    t_values: np.ndarray, 
    loss_values: np.ndarray, 
    loss_name: str,
    num_bins: int = 4,
) -> dict[str, float]:
    """Compute stratified loss metrics across different time bins."""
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

def instantiate_model(cfg: DictConfig) -> tuple[torch.nn.Module, dict[str, torch.nn.Module]]:
    score_model = hydra.utils.instantiate(cfg.score_model)
    sdes = hydra.utils.instantiate(cfg.sdes)
    return score_model, sdes

def collate_fn_filter_none(batch):
    """Custom collate function that filters out None values."""
    batch = [x for x in batch if x is not None]
    if len(batch) == 0:
        return None
    collater = Collater(None, None)
    return collater(batch)

def _collate_fn(data_list):
    """Simple collate function for batching."""
    valid_data = [d for d in data_list if d is not None]
    if not valid_data:
        return None
    return Batch.from_data_list(valid_data)

def _collate_fn_ensemble(batch):
    """Collate function for ensemble mode (K structures per sample)."""
    
    K_per_sample = [len(item) if isinstance(item, list) else 1 for item in batch]
    K = max(K_per_sample)
    
    shuffled_batch = []
    for item in batch:
        if isinstance(item, list) and len(item) > 1:
            anchor_idx = random.randint(0, len(item) - 1)
            reordered = [item[anchor_idx]] + [item[i] for i in range(len(item)) if i != anchor_idx]
            shuffled_batch.append(reordered)
        else:
            shuffled_batch.append(item if isinstance(item, list) else [item])
    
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
