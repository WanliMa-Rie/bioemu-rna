"""
Standalone script for sampling RNA structures from test set and generating full-atom PDB files.

Workflow:
1. Load test set clusters (with embeddings and GT structures)
2. Sample C4' coordinates and orientations from the diffusion model
3. Predict torsion angles using the model at t=0
4. Reconstruct full-atom structures using RNA-FrameFlow converter
5. Save PDB files organized by RNA ID

Output structure:
    output_dir/
        visualization/
            {cluster_id}/
                gt_structure/
                    {pdb_id}.pdb
                    ...
                sampled_structure/
                    sample_0000.pdb
                    sample_0001.pdb
                    ...

Usage:
    python -m bioemu.test.sample_and_visualize \
        --output_dir /projects/u5cs/wanli/bioemu_runs/rna_cluster_v3 \
        --data_root /projects/u5cs/wanli/rna_cluster_data \
        --num_clusters 3 \
        --num_samples 10
"""

import argparse
import json
import logging
import random
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import yaml
import hydra
from torch_geometric.data.batch import Batch
from tqdm import tqdm

from bioemu.chemgraph import ChemGraph
from bioemu.sde_lib import SDE
from bioemu.training.rna_backbone_utils import parse_rna_pdb, get_sequence_from_aatype

# Import the new RNA-FrameFlow converter
from bioemu.test.backbone_converter import (
    RNAFrameFlowConverter,
    export_backbone_pdb,
)

logger = logging.getLogger(__name__)

# RNA nucleotide mapping
_NODE_LABEL_MAPPING: dict[str, int] = {
    "A": 1,
    "C": 2,
    "G": 3,
    "U": 4,
    "X": 0,
}


def _parse_backbone_from_pdb(pdb_path):
    """Parse RNA backbone from PDB file.
    
    Wrapper around parse_rna_pdb that returns (sequence, pos, orientations).
    
    Returns:
        sequence: str - RNA sequence
        pos: torch.Tensor [L, 3] - C4' positions in nm
        orientations: torch.Tensor [L, 3, 3] - rotation matrices (identity for now)
    """
    from pathlib import Path
    parsed = parse_rna_pdb(str(Path(pdb_path)))
    
    # Get sequence from aatype
    sequence = get_sequence_from_aatype(parsed["aatype"])
    
    # Get C4' positions (bb_positions is already centered, in Angstrom)
    bb_positions = parsed["bb_positions"]  # [L, 3] in Angstrom
    
    # Convert to torch tensor (keep in Angstroms, model is trained on Angstroms)
    pos = torch.from_numpy(bb_positions).float()
    
    # Use identity orientations (we don't have rotation info from simple parsing)
    L = pos.shape[0]
    orientations = torch.eye(3).unsqueeze(0).expand(L, -1, -1).clone()
    
    return sequence, pos, orientations


def load_model_from_checkpoint(
    ckpt_path: str | Path,
    model_config_path: str | Path,
) -> torch.nn.Module:
    """Load score model from checkpoint and config."""
    from bioemu.models import DiGConditionalScoreModel
    
    with open(model_config_path) as f:
        model_config = yaml.safe_load(f)
    
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    
    # Handle different checkpoint formats
    state_dict = None
    
    if isinstance(ckpt, dict):
        # Training checkpoint format: {model, ema, optimizer, step, epoch, ...}
        if "ema" in ckpt and ckpt["ema"] is not None:
            ema_data = ckpt["ema"]
            # EMA wrapper format: {decay, shadow}
            if isinstance(ema_data, dict) and "shadow" in ema_data:
                state_dict = ema_data["shadow"]
                logger.info("Using EMA shadow weights from training checkpoint")
            else:
                state_dict = ema_data
                logger.info("Using EMA weights from training checkpoint")
        elif "model" in ckpt:
            state_dict = ckpt["model"]
            logger.info("Using model state dict from training checkpoint")
        # Alternative format from train_diffusion.py
        elif "model_state_dict" in ckpt:
            state_dict = ckpt["model_state_dict"]
        elif "ema_model_state_dict" in ckpt:
            state_dict = ckpt["ema_model_state_dict"]
            logger.info("Using EMA model state dict")
        else:
            # Assume the dict itself is the state dict
            state_dict = ckpt
    else:
        state_dict = ckpt
    
    # Auto-detect predict_var from checkpoint
    # If checkpoint doesn't have variance layers, set predict_var=False
    has_var_layers = any("fc_L_local" in k or "fc_C_global" in k for k in state_dict.keys())
    if not has_var_layers:
        logger.info("Checkpoint trained without variance prediction, setting predict_var=False")
        model_config["score_model"]["predict_var"] = False
    
    score_model: DiGConditionalScoreModel = hydra.utils.instantiate(
        model_config["score_model"]
    )
    
    # Use strict=False to handle missing buffers (like step_emb.dummy)
    missing, unexpected = score_model.load_state_dict(state_dict, strict=False)
    if missing:
        logger.warning(f"Missing keys in checkpoint (may be buffers): {missing}")
    if unexpected:
        logger.warning(f"Unexpected keys in checkpoint: {unexpected}")
    
    return score_model


def load_sdes(
    model_config_path: str | Path,
    cache_so3_dir: str | Path | None = None,
) -> dict[str, SDE]:
    """Instantiate SDEs from config."""
    with open(model_config_path) as f:
        sdes_config = yaml.safe_load(f)["sdes"]
    
    if cache_so3_dir is not None:
        sdes_config["node_orientations"]["cache_dir"] = str(cache_so3_dir)
    
    sdes: dict[str, SDE] = hydra.utils.instantiate(sdes_config)
    return sdes


def get_test_clusters(
    data_root: Path,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> list[Path]:
    """Get test set cluster directories using same split as training."""
    cluster_dirs = sorted([
        d for d in data_root.iterdir()
        if d.is_dir() and d.name.startswith("cluster_")
    ])
    
    random.seed(seed)
    shuffled = cluster_dirs.copy()
    random.shuffle(shuffled)
    
    n_total = len(shuffled)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    
    test_clusters = shuffled[n_train + n_val:]
    logger.info(f"Found {len(test_clusters)} test clusters (out of {n_total} total)")
    return test_clusters


def load_cluster_data(cluster_dir: Path) -> dict:
    """Load all data for a cluster: embeddings, GT structures, and sequence."""
    cluster_id = cluster_dir.name
    rep_id = cluster_id.split("_", 2)[-1]  # e.g., "7pla_B" from "cluster_0000_7pla_B"
    
    embedding_dir = cluster_dir / "embedding"
    structure_dir = cluster_dir / "structure"
    
    # Find embedding files
    single_file = embedding_dir / f"{rep_id}_single.npy"
    pair_file = embedding_dir / f"{rep_id}_pair.npy"
    
    if not single_file.exists() or not pair_file.exists():
        logger.warning(f"Embeddings not found for {cluster_id}")
        return None
    
    single_embeds = torch.from_numpy(np.load(single_file)).float()
    pair_embeds = torch.from_numpy(np.load(pair_file)).float()
    
    # Load GT structures
    gt_structures = []
    for pdb_file in structure_dir.glob("*.pdb"):
        try:
            seq, pos, orientations = _parse_backbone_from_pdb(pdb_file)
            if seq is not None and pos is not None:
                gt_structures.append({
                    "pdb_id": pdb_file.stem.replace("_structure", ""),
                    "pdb_path": pdb_file,
                    "sequence": seq,
                    "pos": pos,
                    "orientations": orientations,
                })
        except Exception as e:
            logger.warning(f"Failed to parse {pdb_file}: {e}")
    
    if not gt_structures:
        logger.warning(f"No valid GT structures for {cluster_id}")
        return None
    
    
    # Try to load sequence from MSA (authoritative for embedding length)
    msa_dir = cluster_dir / "msa"
    msa_sequence = None
    if msa_dir.exists():
        # Look for any .a3m file
        a3m_files = list(msa_dir.glob("*.a3m"))
        if a3m_files:
            # Parse the first A3M file found
            with open(a3m_files[0]) as f:
                lines = f.readlines()
                # Simple parser for A3M/FASTA - assume query is first
                seq_lines = []
                headers_seen = 0
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith(">"):
                        headers_seen += 1
                        if headers_seen > 1:
                            break
                        continue
                    seq_lines.append(line)
                if seq_lines:
                    msa_sequence = "".join(seq_lines)
                    logger.info(f"Loaded sequence from MSA {a3m_files[0].name} (len={len(msa_sequence)})")

    # Use representative sequence (matching embedding length) if MSA not found
    if msa_sequence:
        sequence = msa_sequence
    else:
        rep_struct = next(
            (s for s in gt_structures if rep_id in s["pdb_id"]),
            gt_structures[0]
        )
        sequence = rep_struct["sequence"]
        logger.warning(f"MSA not found, using sequence from PDB {rep_struct['pdb_id']} (len={len(sequence)})")
    
    # Verify embedding dimensions match sequence length
    if single_embeds.shape[0] != len(sequence):
        logger.warning(
            f"Embedding length {single_embeds.shape[0]} != sequence length {len(sequence)} for {cluster_id}"
        )
        return None
    
    return {
        "cluster_id": cluster_id,
        "rep_id": rep_id,
        "sequence": sequence,
        "single_embeds": single_embeds,
        "pair_embeds": pair_embeds,
        "gt_structures": gt_structures,
    }


def build_chemgraph(
    sequence: str,
    single_embeds: torch.Tensor,
    pair_embeds: torch.Tensor,
) -> ChemGraph:
    """Build ChemGraph for sampling."""
    n = len(sequence)
    
    assert single_embeds.shape[0] == n
    assert pair_embeds.shape[0] == pair_embeds.shape[1] == n
    
    n_pair_feats = pair_embeds.shape[-1]
    pair_embeds_flat = pair_embeds.view(n ** 2, n_pair_feats)
    
    edge_index = torch.cat([
        torch.arange(n).repeat_interleave(n).view(1, n ** 2),
        torch.arange(n).repeat(n).view(1, n ** 2),
    ], dim=0)
    
    pos = torch.full((n, 3), float("nan"))
    node_orientations = torch.full((n, 3, 3), float("nan"))
    node_labels = torch.LongTensor([_NODE_LABEL_MAPPING.get(nt, 0) for nt in sequence])
    
    return ChemGraph(
        edge_index=edge_index,
        pos=pos,
        node_orientations=node_orientations,
        single_embeds=single_embeds,
        pair_embeds=pair_embeds_flat,
        sequence=sequence,
        node_labels=node_labels,
    )


def predict_torsions(
    score_model: torch.nn.Module,
    sampled_batch: Batch,
    device: torch.device,
) -> Optional[torch.Tensor]:
    """Predict torsion angles for sampled structures.
    
    Calls the model at t≈0 to get torsion predictions for the final structures.
    
    Args:
        score_model: The trained score model
        sampled_batch: Batch of sampled structures with pos and node_orientations
        device: Device to run on
        
    Returns:
        Torsion angles [B, L, 7, 2] sin/cos format, or None if model doesn't predict torsions
    """
    score_model.eval()
    sampled_batch = sampled_batch.to(device)
    
    # Use t close to 0 for final structure prediction
    t = torch.full((sampled_batch.num_graphs,), 0.001, device=device)
    
    with torch.no_grad():
        model_output = score_model(sampled_batch, t)
    
    if "torsion_angles" not in model_output:
        return None
    
    torsions = model_output["torsion_angles"]  # [N_total, 7, 2] or similar
    
    # Convert to batched format
    batch_idx = sampled_batch.batch
    B = sampled_batch.num_graphs
    L = torsions.shape[0] // B  # Assume equal length
    
    # Reshape to [B, L, 7, 2]
    torsions_batched = torsions.view(B, L, -1, 2)
    
    return torsions_batched


def sample_structures(
    score_model: torch.nn.Module,
    sdes: dict[str, SDE],
    chemgraph: ChemGraph,
    num_samples: int,
    batch_size: int = 10,
    device: str | torch.device = "cuda",
) -> dict[str, torch.Tensor]:
    """Sample RNA structures from the diffusion model.
    
    Returns:
        Dictionary with:
        - pos: [num_samples, L, 3] C4' positions
        - node_orientations: [num_samples, L, 3, 3] rotation matrices
        - torsion_angles: [num_samples, L, 7, 2] torsion sin/cos (if model predicts them)
    """
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    score_model = score_model.to(device)
    score_model.eval()
    
    # Load denoiser
    denoiser_config_path = Path(__file__).parent.parent / "config/denoiser/dpm.yaml"
    if not denoiser_config_path.exists():
        denoiser_config_path = Path(__file__).parent.parent / "config/denoiser/heun.yaml"
    
    with open(denoiser_config_path) as f:
        denoiser_config = yaml.safe_load(f)
    denoiser = hydra.utils.instantiate(denoiser_config)
    
    all_pos = []
    all_orientations = []
    all_torsions = []
    has_torsions = None
    
    for start_idx in tqdm(range(0, num_samples, batch_size), desc="Sampling"):
        n = min(batch_size, num_samples - start_idx)
        context_batch = Batch.from_data_list([chemgraph] * n)
        
        # Denoise to get sampled structures
        sampled_batch = denoiser(
            sdes=sdes,
            device=device,
            batch=context_batch,
            score_model=score_model,
        )
        
        # Predict torsions for sampled structures
        torsions = predict_torsions(score_model, sampled_batch, device)
        
        sampled_list = sampled_batch.to_data_list()
        pos = torch.stack([x.pos for x in sampled_list]).cpu()
        orientations = torch.stack([x.node_orientations for x in sampled_list]).cpu()
        
        all_pos.append(pos)
        all_orientations.append(orientations)
        
        if torsions is not None:
            all_torsions.append(torsions.cpu())
            has_torsions = True
        elif has_torsions is None:
            has_torsions = False
    
    result = {
        "pos": torch.cat(all_pos, dim=0),
        "node_orientations": torch.cat(all_orientations, dim=0),
    }
    
    if has_torsions and all_torsions:
        result["torsion_angles"] = torch.cat(all_torsions, dim=0)
    
    return result


def save_visualization_output(
    cluster_data: dict,
    sampled_pos: torch.Tensor,
    sampled_orientations: torch.Tensor,
    sampled_torsions: Optional[torch.Tensor],
    output_dir: Path,
) -> Path:
    """Save GT and sampled structures in organized directory structure."""
    # Scale positions back to Angstroms (data sampled in normalized space ÷POS_SCALE)
    from bioemu.training.rna_cluster_dataset import POS_SCALE
    sampled_pos = sampled_pos * POS_SCALE
    
    cluster_id = cluster_data["cluster_id"]
    sequence = cluster_data["sequence"]
    
    cluster_output_dir = output_dir / cluster_id
    gt_dir = cluster_output_dir / "gt_structure"
    sampled_dir = cluster_output_dir / "sampled_structure"
    
    gt_dir.mkdir(parents=True, exist_ok=True)
    sampled_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy GT structure PDBs
    for gt_struct in cluster_data["gt_structures"]:
        src_path = gt_struct["pdb_path"]
        dst_path = gt_dir / f"{gt_struct['pdb_id']}.pdb"
        shutil.copy(src_path, dst_path)
    
    n_samples = sampled_pos.shape[0]
    
    if sampled_torsions is not None:
        # Use RNA-FrameFlow converter with torsions for full-atom PDBs
        converter = RNAFrameFlowConverter()
        for i in range(n_samples):
            pdb_path = sampled_dir / f"sample_{i:04d}.pdb"
            converter.save_pdb(
                c4_positions=sampled_pos[i],
                orientations=sampled_orientations[i],
                torsions=sampled_torsions[i],
                sequence=sequence,
                filepath=pdb_path,
            )
        logger.info(f"Saved {n_samples} full-atom PDBs using RNA-FrameFlow converter")
    else:
        # Fallback: save backbone-only PDBs
        logger.warning("No torsion angles available, saving backbone-only (C4') PDBs")
        for i in range(n_samples):
            pdb_path = sampled_dir / f"sample_{i:04d}.pdb"
            export_backbone_pdb(
                positions=sampled_pos[i].numpy(),
                sequence=sequence,
                output_path=pdb_path,
            )
    
    # Save metadata
    metadata = {
        "cluster_id": cluster_id,
        "rep_id": cluster_data["rep_id"],
        "sequence": sequence,
        "sequence_length": len(sequence),
        "num_gt_structures": len(cluster_data["gt_structures"]),
        "num_sampled_structures": n_samples,
        "gt_pdb_ids": [s["pdb_id"] for s in cluster_data["gt_structures"]],
        "has_torsions": sampled_torsions is not None,
    }
    
    with open(cluster_output_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    logger.info(f"Saved {len(cluster_data['gt_structures'])} GT + {n_samples} sampled structures to {cluster_output_dir}")
    return cluster_output_dir


def main():
    parser = argparse.ArgumentParser(
        description="Sample RNA structures from test set and generate PDB files"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Base output directory (will create visualization/ subdirectory)"
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default="/projects/u5cs/wanli/rna_cluster_data",
        help="Root directory containing cluster data"
    )
    parser.add_argument(
        "--num_clusters",
        type=int,
        default=10,
        help="Number of test clusters to process"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=10,
        help="Number of samples to generate per cluster"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=5,
        help="Batch size for sampling"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (defaults to checkpoint_best.pt in output_dir)"
    )
    parser.add_argument(
        "--model_config",
        type=str,
        default=None,
        help="Path to model config YAML"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for cluster selection and sampling"
    )
    parser.add_argument(
        "--cluster_ids",
        type=str,
        nargs="*",
        default=None,
        help="Specific cluster IDs to process (overrides num_clusters)"
    )
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    
    output_dir = Path(args.output_dir)
    data_root = Path(args.data_root)
    
    # Setup output directory
    vis_output_dir = output_dir / "visualization"
    vis_output_dir.mkdir(parents=True, exist_ok=True)
    
    # Load model
    ckpt_path = args.checkpoint
    if ckpt_path is None:
        ckpt_path = output_dir / "checkpoint_best.pt"
        if not ckpt_path.exists():
            ckpt_path = output_dir / "checkpoint_final.pt"
    
    model_config_path = args.model_config
    if model_config_path is None:
        model_config_path = Path(__file__).parent.parent.parent.parent / "config/training/model_config.yaml"
    
    logger.info(f"Loading model from {ckpt_path}")
    logger.info(f"Model config: {model_config_path}")
    
    score_model = load_model_from_checkpoint(ckpt_path, model_config_path)
    sdes = load_sdes(model_config_path)
    
    # Get test clusters
    if args.cluster_ids:
        # Use specified cluster IDs
        cluster_dirs = [data_root / cid for cid in args.cluster_ids if (data_root / cid).exists()]
    else:
        # Get random test clusters
        test_clusters = get_test_clusters(data_root, seed=args.seed)
        random.seed(args.seed + 123)  # Different seed for selection
        cluster_dirs = random.sample(test_clusters, min(args.num_clusters, len(test_clusters)))
    
    logger.info(f"Processing {len(cluster_dirs)} clusters: {[c.name for c in cluster_dirs]}")
    
    # Set sampling seed
    torch.manual_seed(args.seed)
    
    # Process each cluster
    results = []
    for cluster_dir in cluster_dirs:
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing {cluster_dir.name}")
        logger.info(f"{'='*60}")
        
        # Load cluster data
        cluster_data = load_cluster_data(cluster_dir)
        if cluster_data is None:
            logger.warning(f"Skipping {cluster_dir.name} - failed to load data")
            continue
        
        logger.info(f"Sequence length: {len(cluster_data['sequence'])}")
        logger.info(f"GT structures: {len(cluster_data['gt_structures'])}")
        
        # Build ChemGraph
        chemgraph = build_chemgraph(
            sequence=cluster_data["sequence"],
            single_embeds=cluster_data["single_embeds"],
            pair_embeds=cluster_data["pair_embeds"],
        )
        
        # Sample structures (now includes torsions)
        samples = sample_structures(
            score_model=score_model,
            sdes=sdes,
            chemgraph=chemgraph,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
        )
        
        # Save output
        cluster_output = save_visualization_output(
            cluster_data=cluster_data,
            sampled_pos=samples["pos"],
            sampled_orientations=samples["node_orientations"],
            sampled_torsions=samples.get("torsion_angles"),
            output_dir=vis_output_dir,
        )
        
        results.append({
            "cluster_id": cluster_data["cluster_id"],
            "output_dir": str(cluster_output),
            "sequence_length": len(cluster_data["sequence"]),
            "num_gt": len(cluster_data["gt_structures"]),
            "num_sampled": args.num_samples,
            "has_torsions": "torsion_angles" in samples,
        })
    
    # Save overall summary
    summary_path = vis_output_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"DONE! Processed {len(results)} clusters")
    logger.info(f"Output directory: {vis_output_dir}")
    logger.info(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
