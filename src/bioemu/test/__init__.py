"""RNA Ensemble Evaluation Test Module.

This module provides evaluation metrics and scripts for testing RNA structure
ensemble generation models, adapted from AlphaFlow for RNA using C4' atoms.

Main components:
- rna_metrics: AlphaFlow-style evaluation metrics adapted for RNA
- backbone_converter: Wrapper for RhoFold backbone-to-all-atom conversion
- run_evaluation: Single-cluster evaluation script
- evaluate_model: Full test set evaluation
"""

from bioemu.test.rna_metrics import (
    compute_pairwise_rmsd,
    compute_rmsf,
    compute_rmsf_pearson,
    compute_rmwd,
    compute_pca_wasserstein,
    compute_pc_cosine_similarity,
    compute_contact_jaccard,
    analyze_ensemble,
)

__all__ = [
    "compute_pairwise_rmsd",
    "compute_rmsf",
    "compute_rmsf_pearson",
    "compute_rmwd",
    "compute_pca_wasserstein",
    "compute_pc_cosine_similarity",
    "compute_contact_jaccard",
    "analyze_ensemble",
]
