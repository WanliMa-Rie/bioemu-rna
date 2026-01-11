"""Dataset utilities for RNA cluster directory format.

This module provides a dataset class for loading RNA structure data organized
in the cluster directory format:

    cluster_XXXX_id/
    ├── input_data.json         # Index of structures: {cluster_id: [[structure_id, score1, score2], ...]}
    ├── msa/
    │   └── representative.a3m  # Representative MSA
    ├── structure/
    │   ├── structure1.pdb      # PDB structure files
    │   └── ...
    └── embedding/
        ├── representative_single.npy   # Single representation (L, 384)
        └── representative_pair.npy     # Pair representation (L, L, 128)
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal
from omegaconf import DictConfig, OmegaConf

import numpy as np
import torch
from torch.utils.data import Dataset

from bioemu.chemgraph import ChemGraph
from bioemu.training.rna_backbone_utils import (
    parse_rna_pdb,
    needleman_wunsch,
    get_sequence_from_aatype
)

logger = logging.getLogger(__name__)

from bioemu.rna_backbone.data import nucleotide_constants
from tqdm import tqdm

# Import data_transforms for torsion angle computation
from bioemu.rna_backbone.data import data_transforms, rigid_utils as ru
from bioemu.sde_lib import CosineVPSDE
from bioemu.so3_sde import DiGSO3SDE, rot_vf

# Scaling factor for C4' coordinates to normalize for diffusion prior
# RNA structures have std ≈ 10Å, dividing by this makes data match N(0, 1)
POS_SCALE = 10.0



def _compute_frames(
    atom_positions: torch.Tensor, 
    atom_mask: torch.Tensor,
    aatype: torch.Tensor,
    atom_deoxy: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unified RNA frame and torsion computation.
    
    This function processes raw PDB atom coordinates into the SE(3) diffusion space
    (position and orientation) and torsion space using the official AlphaFlow/RNAFrameFlow
    pipeline involving 4x4 rigid transformation matrices.
    
    Args:
        atom_positions: [N, 23, 3] atom coordinates in compact format
        atom_mask: [N, 23] atom validity mask
        aatype: [N] residue type indices
        atom_deoxy: [N] DNA/RNA flags
        
    Returns:
        pos: [N, 3] Backbone positions (extracted via Rigid.get_trans)
        rot: [N, 3, 3] Backbone rotations (extracted via Rigid.get_rot_mats)
        torsion_sin_cos: [N, 8, 2] Torsion angle sin/cos values
        torsion_mask: [N, 8] Torsion angle validity mask
    """
    n_res = atom_positions.shape[0]
    device = atom_positions.device

    # 1. Prepare dictionary in standard format for data_transforms
    na_dict = {
        "aatype": aatype.long(),
        "atom_deoxy": atom_deoxy.bool(),
        "all_atom_positions": atom_positions.double(), # Official pipeline uses double
        "all_atom_mask": atom_mask.double(),
    }
    
    # 2. Transform: 23 atoms -> 27 atoms
    na_dict = data_transforms.make_atom23_masks(na_dict)
    data_transforms.atom23_list_to_atom27_list(
        na_dict, ["all_atom_positions", "all_atom_mask"], inplace=True
    )
    
    # 3. Transform: Atom27 -> 11 Rigid Groups (Group 0 is backbone)
    na_dict = data_transforms.atom27_to_frames(na_dict)
    
    # 4. Transform: Atom27 -> Torsion Angles (8 angles: phi1-phi8)
    na_dict = data_transforms.atom27_to_torsion_angles()(na_dict)

    
    torsion_sin_cos = na_dict["torsion_angles_sin_cos"][:, :8, :].float()
    torsion_mask = na_dict["torsion_angles_mask"][:, :8].float()

    # 5. Extract Position and Rotation using Rigid class (Exact RNAFrameFlow logic)
    # rigidgroups_gt_frames has shape [N, 11, 4, 4]
    rigids = ru.Rigid.from_tensor_4x4(na_dict["rigidgroups_gt_frames"])[:, 0]
    
    pos = rigids.get_trans().float()               # [N, 3]
    rot = rigids.get_rots().get_rot_mats().float() # [N, 3, 3]
    
    return pos, rot, torsion_sin_cos, torsion_mask


@dataclass(frozen=True)
class RNAStructureRecord:
    """Represents a single RNA structure in the cluster directory format."""
    structure_id: str                # e.g., "4r4p_A_structure"
    cluster_id: str                  # e.g., "cluster_0027_4r4p_A"
    cluster_dir: Path                # Full path to cluster directory
    structure_path: Path             # Full path to PDB file
    representative_id: str           # ID of the representative structure
    # Cached data from parsing (using new dict format)
    sequence: str | None = None
    bb_positions: torch.Tensor | None = None    # [N, 3] Backbone positions (centered)
    bb_rotations: torch.Tensor | None = None    # [N, 3, 3] Backbone rotations
    atom_positions: torch.Tensor | None = None  # [N, 23, 3] all atom positions
    atom_mask: torch.Tensor | None = None       # [N, 23] atom masks
    bb_mask: torch.Tensor | None = None         # [N] backbone mask
    aatype: torch.Tensor | None = None          # [N] sequence indices
    torsion_sin_cos: torch.Tensor | None = None # [N, 8, 2] torsion angles (sin, cos)
    torsion_mask: torch.Tensor | None = None    # [N, 8] torsion angle mask
    atom_deoxy: torch.Tensor | None = None      # [N] DNA flag


def _process_cluster_for_cache(cluster_dir: Path) -> tuple[str, dict] | None:
    """Process a single cluster directory for cache generation (for multiprocessing).
    
    This function must be defined at module level to be picklable.
    
    Returns:
        Tuple of (cluster_id, cluster_cache) or None if failed
    """
    cluster_id = cluster_dir.name
    structure_dir = cluster_dir / "structure"
    
    cluster_cache = {
        "cluster_id": cluster_id,
        "structures": {},
    }
    
    # Parse all PDB files in this cluster
    for pdb_file in structure_dir.glob("*.pdb"):
        structure_id = pdb_file.stem.replace("_structure", "")  # e.g. "4r4p_A"
        
        try:
            # Parse PDB
            parsed = parse_rna_pdb(str(pdb_file))
            
            # Get sequence
            sequence = get_sequence_from_aatype(parsed["aatype"])
            
            # Compute frames and torsions
            pos, rot, torsion_sin_cos, torsion_mask = _compute_frames(
                torch.from_numpy(parsed["atom_positions"]),
                torch.from_numpy(parsed["atom_mask"]),
                torch.from_numpy(parsed["aatype"]),
                torch.from_numpy(parsed["atom_deoxy"])
            )
            
            # Cache parsed data
            cluster_cache["structures"][structure_id] = {
                "sequence": sequence,
                "aatype": parsed["aatype"],
                "atom_positions": parsed["atom_positions"],
                "atom_mask": parsed["atom_mask"],
                "torsion_sin_cos": torsion_sin_cos.numpy(),
                "torsion_mask": torsion_mask.numpy(),
                "pos": pos.numpy(),
                "rot": rot.numpy(),
            }
            
        except Exception:
            # Silently skip failed structures
            continue
    
    if cluster_cache["structures"]:
        return cluster_id, cluster_cache
    return None


class RNAClusterDataset(Dataset):
    """Dataset for RNA cluster directory format with pre-computed embeddings.
    
    This dataset loads RNA structures from a cluster-based directory organization
    where each cluster contains:
    - input_data.json: Structure index
    - structure/: PDB files
    - embedding/: Pre-computed AF3 embeddings for the representative
    
    The embeddings are shared across all structures within a cluster (they all
    use the representative's embeddings).
    """

    def __init__(
        self,
        cfg: DictConfig,
        split: Literal["train", "val", "test", "all"] = "all",
    ) -> None:
        """
        Initialize the dataset.
        
        Args:
            cfg: Configuration object.
            split: Which split to use ("train", "val", "test", or "all").
        """
        self.data_root = Path(cfg.data.cluster_data_root)
        self.split = split
        
        # Pull parameters from config
        train_ratio = OmegaConf.select(cfg, "data.train_ratio", default=0.7)
        val_ratio = OmegaConf.select(cfg, "data.val_ratio", default=0.15)
        # test_ratio = OmegaConf.select(cfg, "data.test_ratio", default=0.15) # Unused in logic but good to align
        seed = OmegaConf.select(cfg, "data.split_seed", default=42)
        
        # Ensemble settings
        self.ensemble_k = 1
        var_enabled = OmegaConf.select(cfg, "training.var.enabled", default=False)
        if var_enabled and split == "train":
            self.ensemble_k = OmegaConf.select(cfg, "training.var.ensemble_k", default=1)
            
        self.new_data = OmegaConf.select(cfg, "data.new_data", default=False)
        self.real_structure = OmegaConf.select(cfg, "data.real_structure", default=False)
        
        # Check for preprocessed cache and auto-generate if missing
        cache_file = self.data_root / "dataset_cache.pkl"
        if cache_file.exists():
            logger.info(f"Loading preprocessed cache from {cache_file}...")
            import pickle
            with open(cache_file, 'rb') as f:
                self._cache = pickle.load(f)
            logger.info(f"  Loaded {len(self._cache.get('clusters', {}))} cached clusters")
        else:
            logger.warning(f"No cache found at {cache_file}")
            logger.info("Generating cache (this will take 5-30 minutes, but only happens once)...")
            self._cache = self._generate_cache()
            
            # Save cache for future runs
            logger.info(f"Saving cache to {cache_file}...")
            import pickle
            with open(cache_file, 'wb') as f:
                pickle.dump(self._cache, f, protocol=pickle.HIGHEST_PROTOCOL)
            cache_size_mb = cache_file.stat().st_size / (1024 * 1024)
            logger.info(f"Cache saved ({cache_size_mb:.1f} MB)")
            logger.info(f"Next training run will be ~100x faster!")
    
        # Discover all cluster directories
        cluster_dirs = sorted([
            d for d in self.data_root.iterdir()
            if d.is_dir() and d.name.startswith("cluster_")
        ])
        
        # Split clusters into train/val/test
        rng = random.Random(seed)
        cluster_dirs_shuffled = cluster_dirs.copy()
        rng.shuffle(cluster_dirs_shuffled)
        
        n_total = len(cluster_dirs_shuffled)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        train_clusters = set(cluster_dirs_shuffled[:n_train])
        val_clusters = set(cluster_dirs_shuffled[n_train:n_train + n_val])
        test_clusters = set(cluster_dirs_shuffled[n_train + n_val:])
        
        # Filter clusters based on split
        if split == "train":
            selected_clusters = train_clusters
        elif split == "val":
            selected_clusters = val_clusters
        elif split == "test":
            selected_clusters = test_clusters
        else:  # "all"
            selected_clusters = set(cluster_dirs)
        
        # Build records from selected clusters
        self.records: list[RNAStructureRecord] = []
        self._representative_sequences: dict[str, str] = {}
        self._rep_single_paths: dict[str, Path] = {}
        self._rep_pair_paths: dict[str, Path] = {}
        self._alignment_cache: dict[tuple[str, str], list[float]] = {}
        
        for cluster_dir in tqdm(sorted(selected_clusters), desc=f"Loading {split} clusters"):
            if self.new_data:
                self._load_cluster_new_format(cluster_dir)
            else:
                self._load_cluster(cluster_dir)
        
        
        logger.info(f"RNAClusterDataset: Loaded {len(self.records)} structures from "
                    f"{len(selected_clusters)} clusters (split={split})")
        
        # Map cluster_id to list of global indices for efficient sampling
        self._cluster_to_indices: dict[str, list[int]] = {}
        for idx, record in enumerate(self.records):
            if record.cluster_id not in self._cluster_to_indices:
                self._cluster_to_indices[record.cluster_id] = []
            self._cluster_to_indices[record.cluster_id].append(idx)
    
    def _generate_cache(self) -> dict:
        """Generate cache by preprocessing all PDB files in the dataset (parallelized)."""
        from tqdm import tqdm
        from concurrent.futures import ProcessPoolExecutor, as_completed
        import multiprocessing
        
        cache = {
            "clusters": {},
            "version": "1.0",
        }
        
        # Find all cluster directories
        cluster_dirs = sorted([
            d for d in self.data_root.iterdir()
            if d.is_dir() and d.name.startswith("cluster_")
        ])
        
        logger.info(f"  Found {len(cluster_dirs)} clusters to process")
        
        # Use multiprocessing for speedup
        num_workers = min(16, multiprocessing.cpu_count())
        logger.info(f"  Using {num_workers} parallel workers")
        
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            futures = {
                executor.submit(_process_cluster_for_cache, cluster_dir): cluster_dir 
                for cluster_dir in cluster_dirs
            }
            
            # Collect results with progress bar
            for future in tqdm(as_completed(futures), total=len(futures), desc="  Preprocessing clusters"):
                try:
                    result = future.result()
                    if result is not None:
                        cluster_id, cluster_cache = result
                        cache["clusters"][cluster_id] = cluster_cache
                except Exception as e:
                    # Log error but continue
                    pass
        
        logger.info(f"  Preprocessed {len(cache['clusters'])} clusters")
        return cache


    def _load_structure_record(
        self, 
        cluster_id: str, 
        structure_id: str, 
        pdb_path: Path, 
        rep_id: str,
        rep_sequence: str | None = None
    ) -> RNAStructureRecord | None:
        """Standardized helper to load or parse a single structure and return a record.
        
        Inputs:
            cluster_id: Cluster identifier (e.g., "cluster_0027_4r4p_A")
            structure_id: Structure identifier (e.g., "4r4p_A_structure")
            pdb_path: Full path to the PDB file
            rep_id: Representative structure ID for this cluster (e.g., "4r4p_A")
        
        Returns:
            structure_id: Structure identifier (e.g., "4r4p_A_structure")
            cluster_id: Cluster identifier (e.g., "cluster_0027_4r4p_A")
            cluster_dir: Full path to cluster directory (e.g. /data/cluster_0027_4r4p_A)
            structure_path: Full path to PDB file (e.g., /data/cluster_0027_4r4p_A/structure/4r4p_A_structure.pdb)
            representative_id: ID of the representative structure (e.g., "4r4p_A")
            sequence: Nucleotide sequence string (e.g., "AUGCUA...")
            bb_positions: [N, 3] C4' positions (centered)
            bb_rotations: [N, 3, 3] Backbone (rigid 0) rotations
            atom_positions: [N, 23, 3] All atom positions
            atom_mask: [N, 23] All atom masks (1=present, 0=missing)
            bb_mask: [N] C4' mask (1=present, 0=missing)
            aatype: [N] Nucleotide type indices (0: A, 1: C, 2: G, 3: U, 4: others)
            torsion_sin_cos: [N, 8, 2] Torsion angle sin/cos values
            torsion_mask: [N, 8] Torsion angle masks
            atom_deoxy: [N] Deoxy atom mask (True=RNA, False=DNA)
        """
        # 1. Extract from cache if available
        cache_entry = None
        if self._cache:
            c_dict = self._cache.get("clusters", {}).get(cluster_id, {}).get("structures", {})
            cache_entry = c_dict.get(structure_id) or c_dict.get(structure_id.replace("_structure", ""))

        if cache_entry:
            try:
                sequence = cache_entry["sequence"]
                aatype = torch.from_numpy(cache_entry["aatype"]).long()
                atom_pos = torch.from_numpy(cache_entry["atom_positions"]).float()
                atom_mask = torch.from_numpy(cache_entry["atom_mask"]).float()
                tors_sc = torch.from_numpy(cache_entry["torsion_sin_cos"]).float()
                tors_mask = torch.from_numpy(cache_entry["torsion_mask"]).float()
                atom_deoxy = torch.zeros_like(aatype, dtype=torch.bool)
                
                if "pos" in cache_entry and "rot" in cache_entry:
                    bb_pos = torch.from_numpy(cache_entry["pos"]).float()
                    bb_rot = torch.from_numpy(cache_entry["rot"]).float()
                else:
                    bb_pos, bb_rot, _, _ = _compute_frames(atom_pos, atom_mask, aatype, atom_deoxy)
                
                bb_mask = atom_mask[:, nucleotide_constants.compact_atom_order["C4'"]]
            except Exception as e:
                logger.warning(f"Cache load error for {structure_id}: {e}, falling back to parsing.")
                cache_entry = None

        # 2. Parse from PDB if cache missing or failed
        if not cache_entry:
            try:
                parsed = parse_rna_pdb(str(pdb_path))
                sequence = get_sequence_from_aatype(parsed["aatype"])
                atom_pos = torch.from_numpy(parsed["atom_positions"]).float()
                atom_mask = torch.from_numpy(parsed["atom_mask"]).float()
                aatype = torch.from_numpy(parsed["aatype"]).long()
                atom_deoxy = torch.from_numpy(parsed["atom_deoxy"]).bool()
                bb_mask = torch.from_numpy(parsed["bb_mask"]).float()

                # Official frame and torsion computation
                bb_pos, bb_rot, tors_sc, tors_mask = _compute_frames(
                    atom_pos, atom_mask, aatype, atom_deoxy
                )
            except Exception as e:
                logger.warning(f"Skipping {structure_id}: {e}")
                return None

        # 3. Center raw coordinates (relative to own backbone centroid)
        valid_indices = bb_mask.bool()
        if valid_indices.sum() > 0:
            centroid = bb_pos[valid_indices].mean(dim=0, keepdim=True)
            bb_pos = bb_pos - centroid
            atom_pos = atom_pos - centroid.unsqueeze(1)

        # 4. Map to Representative Sequence (Optional)
        if rep_sequence is not None:
            n_rep = len(rep_sequence)
            aligned_struct, aligned_rep = needleman_wunsch(sequence, rep_sequence)
            
            # Prepare mapped tensors (size L)
            mapped_pos = torch.zeros((n_rep, 3), dtype=torch.float32)
            mapped_rot = torch.eye(3, dtype=torch.float32).unsqueeze(0).repeat(n_rep, 1, 1)
            mapped_mask = torch.zeros(n_rep, dtype=torch.float32)
            mapped_aatype = torch.zeros(n_rep, dtype=torch.long) # Default to A (0) or others?
            mapped_tors_sc = torch.zeros((n_rep, 8, 2), dtype=torch.float32)
            mapped_tors_mask = torch.zeros((n_rep, 8), dtype=torch.float32)
            
            # Map based on indices in nucleotide_constants (RNA base: A:4, C:5, G:6, U:7)
            rna_map = {'A': 4, 'C': 5, 'G': 6, 'U': 7}
            for i, nt in enumerate(rep_sequence):
                mapped_aatype[i] = rna_map.get(nt, 4)

            i_struct, i_rep = 0, 0
            for aa_s, aa_r in zip(aligned_struct, aligned_rep):
                if aa_s != "-" and aa_r != "-":
                    if bb_mask[i_struct] > 0:
                        mapped_pos[i_rep] = bb_pos[i_struct]
                        mapped_rot[i_rep] = bb_rot[i_struct]
                        mapped_mask[i_rep] = 1.0
                        mapped_aatype[i_rep] = aatype[i_struct].long()
                        
                        if tors_sc is not None:
                            mapped_tors_sc[i_rep] = tors_sc[i_struct]
                            mapped_tors_mask[i_rep] = tors_mask[i_struct]
                    i_struct += 1
                    i_rep += 1
                elif aa_s == "-": i_rep += 1
                elif aa_r == "-": i_struct += 1
            
            # Re-center based on the aligned subset only
            if mapped_mask.sum() > 0:
                mapped_centroid = mapped_pos[mapped_mask.bool()].mean(dim=0, keepdim=True)
                mapped_pos = (mapped_pos - mapped_centroid) * mapped_mask.unsqueeze(-1)
            
            bb_pos, bb_rot, bb_mask, aatype, tors_sc, tors_mask = (
                mapped_pos, mapped_rot, mapped_mask, mapped_aatype, mapped_tors_sc, mapped_tors_mask
            )
            sequence = rep_sequence

        return RNAStructureRecord(
            structure_id=structure_id, cluster_id=cluster_id, cluster_dir=pdb_path.parent.parent,
            structure_path=pdb_path, representative_id=rep_id, sequence=sequence,
            bb_positions=bb_pos, bb_rotations=bb_rot, atom_positions=atom_pos,
            atom_mask=atom_mask, bb_mask=bb_mask, aatype=aatype,
            torsion_sin_cos=tors_sc, torsion_mask=tors_mask, atom_deoxy=atom_deoxy,
        )

    def _load_cluster(self, cluster_dir: Path) -> None:
        """Load all structures from a single cluster directory."""
        input_data_path = cluster_dir / "input_data.json"
        with open(input_data_path) as f:
            cluster_data = json.load(f)
        
        cluster_id = list(cluster_data.keys())[0]
        members = cluster_data[cluster_id]
        
        dir_name = cluster_dir.name
        parts = dir_name.split("_", 2)
        if len(parts) >= 3:
            rep_id = parts[2]
        else:
            return

        structure_dir = cluster_dir / "structure"
        embedding_dir = cluster_dir / "embedding"
        
        # Resolve representative sequence
        rep_seq = None
        msa_path = cluster_dir / "msa" / f"{rep_id}.a3m"
        try:
            with open(msa_path, "r") as f:
                lines = f.readlines()
                seq_parts = []
                found_query = False
                for line in lines:
                    line = line.strip()
                    if line.startswith(">"):
                        if found_query: break
                        found_query = True
                    elif found_query:
                        seq_parts.append(line.upper().replace("T", "U"))
                if seq_parts:
                    rep_seq = "".join(seq_parts)
        except Exception: pass
        
        if not rep_seq: return
        self._representative_sequences[cluster_id] = rep_seq
        
        single_path = embedding_dir / f"{rep_id}_single.npy"
        pair_path = embedding_dir / f"{rep_id}_pair.npy"
        if not (single_path.exists() and pair_path.exists()): return
        
        self._rep_single_paths[cluster_id] = single_path
        self._rep_pair_paths[cluster_id] = pair_path

        for member in members:
            structure_id = member[0]
            pdb_path = structure_dir / f"{structure_id}_structure.pdb"
            if not pdb_path.exists():
                pdb_path = structure_dir / f"{structure_id}.pdb"
            if not pdb_path.exists(): continue
            
            record = self._load_structure_record(cluster_id, structure_id, pdb_path, rep_id, rep_seq)
            if record:
                self.records.append(record)

    def _load_cluster_new_format(self, cluster_dir: Path) -> None:
        """Load all structures from a single cluster directory (NEW format)."""
        input_data_path = cluster_dir / "input_data.json"
        with open(input_data_path) as f:
            cluster_data = json.load(f)
        
        rep_id = cluster_data["representative_id"]
        rep_seq = cluster_data["sequence"].upper()
        
        structure_ids = list(cluster_data["structure_ids"])
        if "af3_structures_ids" in cluster_data and not self.real_structure:
            structure_ids.extend(cluster_data["af3_structures_ids"])
        
        cluster_id = cluster_dir.name
        structure_dir = cluster_dir / "structure"
        embedding_dir = cluster_dir / "embedding"
        
        self._representative_sequences[cluster_id] = rep_seq
        
        single_path = embedding_dir / f"{rep_id}_single.npy"
        pair_path = embedding_dir / f"{rep_id}_pair.npy"
        if not (single_path.exists() and pair_path.exists()): return
        
        self._rep_single_paths[cluster_id] = single_path
        self._rep_pair_paths[cluster_id] = pair_path

        for structure_id in structure_ids:
            pdb_path = structure_dir / f"{structure_id}.pdb"
            if not pdb_path.exists():
                pdb_path = structure_dir / f"{structure_id}_structure.pdb"
            if not pdb_path.exists(): continue
            
            record = self._load_structure_record(cluster_id, structure_id, pdb_path, rep_id, rep_seq)
            if record:
                self.records.append(record)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> ChemGraph | list[ChemGraph] | None:
        """Get item(s) by index."""
        record = self.records[idx]
        
        # Standard mode
        if self.ensemble_k == 1:
            return self._build_chemgraph(record)
        
        # Distribution mode: K samples from same cluster
        cluster_id = record.cluster_id
        cluster_indices = self._cluster_to_indices.get(cluster_id, [idx])
        K_actual = min(len(cluster_indices), self.ensemble_k)

        if idx in cluster_indices:
            others = [i for i in cluster_indices if i != idx]
            sampled = [idx] + random.sample(others, min(K_actual - 1, len(others)))
        else:
            sampled = random.sample(cluster_indices, K_actual)

        chemgraphs = []
        for i in sampled:
            cg = self._build_chemgraph(self.records[i])
            if cg is not None:
                chemgraphs.append(cg)
        return chemgraphs

    def _build_chemgraph(self, record: RNAStructureRecord) -> ChemGraph:
        """Build a ChemGraph from a pre-mapped structural record."""
        cluster_id = record.cluster_id
        rep_sequence = self._representative_sequences[cluster_id]
        n_rep = len(rep_sequence)
        
        # 1. Load Embeddings (shared for cluster)
        single_embeds = torch.from_numpy(np.load(self._rep_single_paths[cluster_id], allow_pickle=False)).float()
        pair_embeds = torch.from_numpy(np.load(self._rep_pair_paths[cluster_id], allow_pickle=False)).float()
        pair_embeds = pair_embeds.reshape(n_rep * n_rep, -1)


        # 2. Build Graph Structure
        edge_index = torch.cat([
            torch.arange(n_rep).repeat_interleave(n_rep).view(1, -1),
            torch.arange(n_rep).repeat(n_rep).view(1, -1)
        ], dim=0)
        
        return ChemGraph(
            edge_index=edge_index,
            pos=record.bb_positions / POS_SCALE,
            node_orientations=record.bb_rotations,
            node_labels=record.aatype,
            residue_mask=record.bb_mask,
            pos_is_known=record.bb_mask.bool(),
            single_embeds=single_embeds,
            pair_embeds=pair_embeds,
            torsion_angles_sin_cos=record.torsion_sin_cos,
            torsion_angles_mask=record.torsion_mask,
            sequence=rep_sequence,
            system_id=record.structure_id,
            cluster_id=cluster_id,
        )


