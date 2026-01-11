"""Dataset utilities for training BioEmu diffusion models."""

from __future__ import annotations

import gzip
import json
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np
import torch
from torch.utils.data import Dataset

from bioemu.chemgraph import ChemGraph
from bioemu.get_embeds_af3 import get_af3_embeds
from bioemu.training.rna_backbone_utils import (
    NODE_LABEL_MAPPING,
    ParsedBackbone,
    alignment_mask,
    parse_rna_backbone,
)


@dataclass(frozen=True)
class StructureRecord:
    """Represents a single AFDB structure available for training."""

    structure_id: str
    cluster_id: str
    mean_plddt: float
    std_plddt: float


class _StructureStore:
    """Light-weight loader that can read gzipped PDBs from a directory or tar."""

    def __init__(self, root: Path) -> None:
        self.root = root
        if root.is_dir():
            self.mode = "dir"
        else:
            if not root.is_file():
                raise FileNotFoundError(root)
            self.mode = "tar"
            with tarfile.open(root, "r:*") as tar:
                self._members = {}
                for member in tar:
                    if not member.name.endswith(".pdb.gz"):
                        continue
                    name = Path(member.name).name
                    key = name[:-7] if name.endswith(".pdb.gz") else Path(name).stem
                    self._members[key] = member

    def open_handle(self, structure_id: str):
        if self.mode == "dir":
            path = self.root / f"{structure_id}.pdb.gz"
            if not path.is_file():
                raise FileNotFoundError(path)
            return gzip.open(path, "rt")
        member = self._members.get(structure_id)
        if member is None:
            raise FileNotFoundError(f"{structure_id} not present in {self.root}")
        tar = tarfile.open(self.root, "r:*")
        extracted = tar.extractfile(member)
        if extracted is None:
            tar.close()
            raise RuntimeError(f"Failed to extract {structure_id} from {self.root}")
        return _TarHandleWrapper(tar, gzip.open(extracted, "rt"))

    def preload_sequences(self, structure_ids: Iterable[str]) -> dict[str, str]:
        """Preloads sequences for a set of structure IDs efficiently."""
        needed = set(structure_ids)
        results = {}
        
        if self.mode == "dir":
            for sid in needed:
                path = self.root / f"{sid}.pdb.gz"
                if path.is_file():
                    with gzip.open(path, "rt") as f:
                        try:
                            parsed = parse_rna_backbone(f)
                            results[sid] = parsed.sequence
                        except Exception:
                            pass
        else:
            # Tar mode: open once and iterate if possible, or just open once
            # Since we can't easily random access compressed tar without reopening or scanning,
            # we will try to be smart. If it's a tar file, we can open it once.
            # However, tarfile.extractfile on a compressed tarfile (r:*) might still be slow if we jump around.
            # But it is definitely faster than reopening the file 6000 times.
            try:
                with tarfile.open(self.root, "r:*") as tar:
                    for sid in needed:
                        member = self._members.get(sid)
                        if member:
                            f = tar.extractfile(member)
                            if f:
                                with gzip.open(f, "rt") as handle:
                                    try:
                                        parsed = parse_rna_backbone(handle)
                                        results[sid] = parsed.sequence
                                    except Exception:
                                        pass
            except Exception:
                pass
        return results


class _TarHandleWrapper:
    """Ensures both tarfile and gzip handles are closed together."""

    def __init__(self, tar: tarfile.TarFile, handle) -> None:
        self._tar = tar
        self._handle = handle

    def __getattr__(self, item):
        return getattr(self._handle, item)

    def __iter__(self):
        return iter(self._handle)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        self._handle.close()
        self._tar.close()


class AFDBStructureDataset(Dataset):
    """Returns ChemGraph objects built from AFDB cluster definitions."""

    def __init__(
        self,
        cluster_definitions_path: str | Path,
        structures_path: str | Path,
        cache_embeds_dir: str | Path | None = None,
        use_representatives_only: bool = False,
        af3_model_name: str = "af3_mock",
        af3_checkpoint_path: str | None = None,
        max_seq_len: int | None = None,
    ) -> None:
        """
        Initialize the dataset.
        
        Args:
            cluster_definitions_path: Path to cluster definitions JSON.
            structures_path: Path to structure files (tar or directory).
            cache_embeds_dir: Directory to cache embeddings.
            cache_embeds_dir: Directory to cache embeddings.
            use_representatives_only: Whether to use only cluster representatives.
            af3_model_name: AF3 model name/version.
            af3_checkpoint_path: Path to AF3 weights.
            max_seq_len: Maximum sequence length to include (longer sequences are skipped).
        """
        self.cluster_definitions_path = Path(cluster_definitions_path)
        self.structure_store = _StructureStore(Path(structures_path))
        self._sequence_cache: dict[str, str] = {}
        self._alignment_cache: dict[tuple[str, str], list[float]] = {}
        with self.cluster_definitions_path.open() as f:
            cluster = json.load(f)

        self.records: list[StructureRecord] = []
        self._representative_sequences: dict[str, str] = {}
        self._representative_ids: dict[str, str] = {}

        # Preload all representative sequences efficiently
        rep_ids_to_load = set()
        for cluster_id, members in cluster.items():
            if not members:
                continue
            representative = max(members, key=lambda item: item[1])
            rep_ids_to_load.add(representative[0])
        
        self._sequence_cache.update(self.structure_store.preload_sequences(rep_ids_to_load))

        for cluster_id, members in cluster.items():
            if not members:
                continue
            representative = max(members, key=lambda item: item[1])
            rep_id = representative[0]
            rep_seq = self._load_sequence(rep_id)
            self._representative_sequences[cluster_id] = rep_seq
            self._representative_ids[cluster_id] = rep_id
            subset = [representative] if use_representatives_only else members
            for structure_id, mean_plddt, std_plddt in subset:
                self.records.append(
                    StructureRecord(
                        structure_id=structure_id,
                        cluster_id=cluster_id,
                        mean_plddt=mean_plddt,
                        std_plddt=std_plddt,
                    )
                )

        if not self.records:
            raise ValueError("Cluster definition file did not yield any structures.")
        self.cache_embeds_dir = cache_embeds_dir
        self.af3_model_name = af3_model_name
        self.af3_checkpoint_path = af3_checkpoint_path
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> ChemGraph | None:
        record = self.records[idx]
        with self.structure_store.open_handle(record.structure_id) as handle:
            parsed = parse_rna_backbone(handle)

        # Skip sequences that are too long (before computing embeddings to save memory)
        if self.max_seq_len is not None and len(parsed.sequence) > self.max_seq_len:
            return None

        chemgraph = self._build_chemgraph(
            parsed,
            record.structure_id,
            record.cluster_id,
        )
        chemgraph.cluster_id = record.cluster_id  # Useful for sampling stats.
        chemgraph.mean_plddt = record.mean_plddt
        chemgraph.std_plddt = record.std_plddt
        return chemgraph

    def _build_chemgraph(
        self,
        parsed: ParsedBackbone,
        system_id: str,
        cluster_id: str,
    ) -> ChemGraph:
        sequence = parsed.sequence
        rep_sequence = self._representative_sequences[cluster_id]
        cache_key = (system_id, cluster_id)
        mask_list = self._alignment_cache.get(cache_key)
        if mask_list is None:
            mask_list = alignment_mask(sequence, rep_sequence)
            self._alignment_cache[cache_key] = mask_list
        residue_mask = torch.tensor(mask_list, dtype=torch.float32)
        if residue_mask.shape[0] != parsed.trans_nm.shape[0]:
            raise ValueError(
                f"Residue mask length {residue_mask.shape[0]} does not match structure length {parsed.trans_nm.shape[0]}"
            )
        # Get embeddings (AF3 only)
        single_file, pair_file = get_af3_embeds(
            seq=sequence,
            cache_embeds_dir=self.cache_embeds_dir,
            model_name=self.af3_model_name,
            checkpoint_path=self.af3_checkpoint_path,
        )
        single_embeds = torch.from_numpy(np.load(single_file, allow_pickle=False)).float()
        pair_embeds = torch.from_numpy(np.load(pair_file, allow_pickle=False)).float()
        n = len(sequence)
        if pair_embeds.shape[0] != n or pair_embeds.shape[1] != n:
            raise ValueError(f"Pair embedding shape {pair_embeds.shape} does not match {n}.")
        pair_embeds = pair_embeds.view(n * n, pair_embeds.shape[-1])

        edge_index = torch.cat(
            [
                torch.arange(n).repeat_interleave(n).view(1, n**2),
                torch.arange(n).repeat(n).view(1, n**2),
            ],
            dim=0,
        )
        node_labels = torch.LongTensor([NODE_LABEL_MAPPING.get(aa, 0) for aa in sequence])
        finite_pos = torch.isfinite(parsed.trans_nm).all(dim=1)
        finite_rot = torch.isfinite(parsed.rotmats.view(n, -1)).all(dim=1)
        finite_tors = torch.isfinite(parsed.torsion_sin_cos.view(n, -1)).all(dim=1)
        residue_mask = residue_mask * (finite_pos & finite_rot & finite_tors).float()
        is_na_mask = torch.ones(n, dtype=torch.float32)

        torsions = parsed.torsion_sin_cos.float()
        trans_nm = parsed.trans_nm.float()
        rotmats = parsed.rotmats.float()

        return ChemGraph(
            edge_index=edge_index,
            pos=trans_nm,
            node_orientations=rotmats,
            single_embeds=single_embeds,
            pair_embeds=pair_embeds,
            sequence=sequence,
            system_id=system_id,
            node_labels=node_labels,
            residue_mask=residue_mask,
            torsion_angles=torsions,
            torsion_angles_sin_cos=torsions,
            trans_angstrom=parsed.trans_angstrom.float(),
            is_na_residue_mask=is_na_mask,
        )

    def _load_sequence(self, structure_id: str) -> str:
        cached = self._sequence_cache.get(structure_id)
        if cached is not None:
            return cached
        with self.structure_store.open_handle(structure_id) as handle:
            sequence = parse_rna_backbone(handle).sequence
        self._sequence_cache[structure_id] = sequence
        return sequence


def iter_structure_ids(cluster_definitions_path: str | Path) -> Iterable[str]:
    """Convenience helper for scripts that only need the identifiers."""
    with Path(cluster_definitions_path).open() as f:
        cluster_definitions = json.load(f)
    for members in cluster_definitions.values():
        for structure_id, _, _ in members:
            yield structure_id
