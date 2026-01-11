"""Visualization tools for ensemble quality analysis.

This module provides visualizations to diagnose model performance:
1. RMSF profile comparison (pred vs GT)
2. PCA projection of ensembles
3. Pairwise RMSD distribution comparison
"""

from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import pearsonr


def plot_rmsf_comparison(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
    output_path: Path,
    title: str = "RMSF Comparison",
) -> float:
    """Plot RMSF profiles for predicted vs ground truth ensembles.
    
    Args:
        pred_positions: (N_pred, L, 3) predicted ensemble
        gt_positions: (N_gt, L, 3) ground truth ensemble
        output_path: Path to save the figure
        title: Figure title
        
    Returns:
        Pearson correlation coefficient
    """
    from bioemu.test.rna_metrics import _kabsch_align
    
    def compute_rmsf_with_alignment(positions):
        """Compute RMSF after aligning all structures to mean."""
        n = len(positions)
        
        # Step 1: Compute initial mean
        mean_pos = positions.mean(axis=0)
        
        # Step 2: Align all structures to mean
        aligned = []
        for i in range(n):
            aligned_pos = _kabsch_align(mean_pos, positions[i])
            aligned.append(aligned_pos)
        aligned = np.array(aligned)
        
        # Step 3: Recompute mean after alignment
        mean_pos = aligned.mean(axis=0)
        
        # Step 4: Compute RMSF
        deviations = aligned - mean_pos[None, :, :]
        sq_dist = (deviations ** 2).sum(axis=-1)
        return np.sqrt(sq_dist.mean(axis=0))
    
    rmsf_pred = compute_rmsf_with_alignment(pred_positions)
    rmsf_gt = compute_rmsf_with_alignment(gt_positions)
    
    # Compute correlation
    corr, _ = pearsonr(rmsf_pred, rmsf_gt)
    
    # Plot
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), height_ratios=[3, 1])
    
    # Top: RMSF profiles
    L = len(rmsf_gt)
    x = np.arange(1, L + 1)
    
    axes[0].plot(x, rmsf_gt, 'b-', linewidth=2, label=f'Ground Truth (N={gt_positions.shape[0]})', alpha=0.8)
    axes[0].plot(x, rmsf_pred, 'r-', linewidth=2, label=f'Predicted (N={pred_positions.shape[0]})', alpha=0.8)
    axes[0].fill_between(x, 0, rmsf_gt, alpha=0.2, color='blue')
    axes[0].fill_between(x, 0, rmsf_pred, alpha=0.2, color='red')
    
    axes[0].set_xlabel('Residue', fontsize=12)
    axes[0].set_ylabel('RMSF (nm)', fontsize=12)
    axes[0].set_title(f'{title}\nPearson r = {corr:.3f}', fontsize=14)
    axes[0].legend(loc='upper right', fontsize=10)
    axes[0].set_xlim(1, L)
    axes[0].grid(True, alpha=0.3)
    
    # Bottom: Difference
    diff = rmsf_pred - rmsf_gt
    colors = ['green' if d < 0 else 'red' for d in diff]
    axes[1].bar(x, diff, color=colors, alpha=0.7, width=1)
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1].set_xlabel('Residue', fontsize=12)
    axes[1].set_ylabel('Δ RMSF (pred - GT)', fontsize=10)
    axes[1].set_xlim(1, L)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return float(corr)


def plot_pca_projection(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
    output_path: Path,
    n_components: int = 2,
    title: str = "PCA Projection",
) -> None:
    """Plot ensembles projected onto first 2 PCA components.
    
    Shows whether predicted ensemble covers the same conformational space as GT.
    
    Args:
        pred_positions: (N_pred, L, 3) predicted ensemble
        gt_positions: (N_gt, L, 3) ground truth ensemble
        output_path: Path to save the figure
        n_components: Number of PCA components
        title: Figure title
    """
    from sklearn.decomposition import PCA
    from bioemu.test.rna_metrics import _kabsch_align
    
    # Align all structures to GT mean for fair comparison
    gt_mean = gt_positions.mean(axis=0)
    
    # Align GT structures to GT mean
    gt_aligned = []
    for pos in gt_positions:
        gt_aligned.append(_kabsch_align(gt_mean, pos))
    gt_aligned = np.array(gt_aligned)
    
    # Align pred structures to GT mean (same reference)
    pred_aligned = []
    for pos in pred_positions:
        pred_aligned.append(_kabsch_align(gt_mean, pos))
    pred_aligned = np.array(pred_aligned)
    
    # Flatten positions
    N_pred, L, _ = pred_aligned.shape
    N_gt = gt_aligned.shape[0]
    
    pred_flat = pred_aligned.reshape(N_pred, -1)
    gt_flat = gt_aligned.reshape(N_gt, -1)
    
    # Fit PCA on combined data
    combined = np.concatenate([pred_flat, gt_flat])
    pca = PCA(n_components=n_components)
    combined_proj = pca.fit_transform(combined)
    
    pred_proj = combined_proj[:N_pred]
    gt_proj = combined_proj[N_pred:]
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # GT as blue circles
    ax.scatter(gt_proj[:, 0], gt_proj[:, 1], 
               c='blue', s=100, alpha=0.7, edgecolors='darkblue',
               label=f'Ground Truth (N={N_gt})', marker='o')
    
    # Predictions as red triangles
    ax.scatter(pred_proj[:, 0], pred_proj[:, 1], 
               c='red', s=80, alpha=0.5, edgecolors='darkred',
               label=f'Predicted (N={N_pred})', marker='^')
    
    # Mark centroids
    gt_centroid = gt_proj.mean(axis=0)
    pred_centroid = pred_proj.mean(axis=0)
    ax.scatter([gt_centroid[0]], [gt_centroid[1]], c='blue', s=300, marker='*', 
               edgecolors='white', linewidths=2, zorder=10, label='GT Centroid')
    ax.scatter([pred_centroid[0]], [pred_centroid[1]], c='red', s=300, marker='*', 
               edgecolors='white', linewidths=2, zorder=10, label='Pred Centroid')
    
    ax.set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12)
    ax.set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12)
    ax.set_title(f'{title}\nExplained variance: {sum(pca.explained_variance_ratio_)*100:.1f}%', fontsize=14)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def plot_pairwise_rmsd_distribution(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
    output_path: Path,
    title: str = "Pairwise RMSD Distribution",
) -> dict:
    """Plot distribution of pairwise RMSDs for predicted vs GT ensembles.
    
    Shows whether predicted diversity matches GT diversity.
    
    Args:
        pred_positions: (N_pred, L, 3) predicted ensemble
        gt_positions: (N_gt, L, 3) ground truth ensemble
        output_path: Path to save the figure
        title: Figure title
        
    Returns:
        Dictionary with mean pairwise RMSD for each ensemble
    """
    from bioemu.test.rna_metrics import compute_pairwise_rmsd, _kabsch_align, _compute_rmsd
    
    def compute_all_pairwise_rmsds(positions):
        """Compute all pairwise RMSDs in an ensemble."""
        n = len(positions)
        rmsds = []
        for i in range(n):
            for j in range(i + 1, n):
                pos_j_aligned = _kabsch_align(positions[i], positions[j])
                rmsd = _compute_rmsd(positions[i], pos_j_aligned)
                rmsds.append(rmsd)
        return np.array(rmsds)
    
    pred_rmsds = compute_all_pairwise_rmsds(pred_positions)
    gt_rmsds = compute_all_pairwise_rmsds(gt_positions)
    
    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Histograms
    bins = np.linspace(0, max(pred_rmsds.max(), gt_rmsds.max()) * 1.1, 30)
    ax.hist(gt_rmsds, bins=bins, alpha=0.6, color='blue', 
            label=f'Ground Truth (mean={gt_rmsds.mean():.2f} nm)', density=True)
    ax.hist(pred_rmsds, bins=bins, alpha=0.6, color='red', 
            label=f'Predicted (mean={pred_rmsds.mean():.2f} nm)', density=True)
    
    # Vertical lines for means
    ax.axvline(gt_rmsds.mean(), color='blue', linestyle='--', linewidth=2)
    ax.axvline(pred_rmsds.mean(), color='red', linestyle='--', linewidth=2)
    
    ax.set_xlabel('Pairwise RMSD (nm)', fontsize=12)
    ax.set_ylabel('Density', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return {
        'pred_mean_pairwise_rmsd': float(pred_rmsds.mean()),
        'gt_mean_pairwise_rmsd': float(gt_rmsds.mean()),
        'pred_std_pairwise_rmsd': float(pred_rmsds.std()),
        'gt_std_pairwise_rmsd': float(gt_rmsds.std()),
    }


def create_diagnostic_report(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
    output_dir: Path,
    cluster_name: str = "cluster",
) -> dict:
    """Create full diagnostic visualization report.
    
    Args:
        pred_positions: (N_pred, L, 3) predicted ensemble
        gt_positions: (N_gt, L, 3) ground truth ensemble
        output_dir: Directory to save figures
        cluster_name: Name for titles
        
    Returns:
        Dictionary with all computed metrics
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    metrics = {}
    
    # 1. RMSF comparison
    rmsf_corr = plot_rmsf_comparison(
        pred_positions, gt_positions,
        output_dir / f"{cluster_name}_rmsf_comparison.png",
        title=f"RMSF Comparison - {cluster_name}"
    )
    metrics['rmsf_correlation'] = rmsf_corr
    
    # 2. PCA projection
    plot_pca_projection(
        pred_positions, gt_positions,
        output_dir / f"{cluster_name}_pca_projection.png",
        title=f"PCA Projection - {cluster_name}"
    )
    
    # 3. Pairwise RMSD distribution
    rmsd_stats = plot_pairwise_rmsd_distribution(
        pred_positions, gt_positions,
        output_dir / f"{cluster_name}_pairwise_rmsd_dist.png",
        title=f"Pairwise RMSD Distribution - {cluster_name}"
    )
    metrics.update(rmsd_stats)
    
    print(f"Diagnostic report saved to {output_dir}")
    print(f"  - RMSF correlation: {rmsf_corr:.3f}")
    print(f"  - Pred pairwise RMSD: {rmsd_stats['pred_mean_pairwise_rmsd']:.2f} nm")
    print(f"  - GT pairwise RMSD: {rmsd_stats['gt_mean_pairwise_rmsd']:.2f} nm")
    
    return metrics


if __name__ == "__main__":
    # Example usage
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory with predicted PDBs")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory with GT PDBs")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for figures")
    parser.add_argument("--cluster_name", type=str, default="cluster", help="Cluster name for titles")
    
    args = parser.parse_args()
    
    from bioemu.test.backbone_converter import load_backbone_positions
    
    # Load positions from PDB files
    pred_paths = sorted(Path(args.pred_dir).glob("*.pdb"))
    gt_paths = sorted(Path(args.gt_dir).glob("*.pdb"))
    
    pred_positions = np.stack([load_backbone_positions(p) for p in pred_paths])
    gt_positions = np.stack([load_backbone_positions(p) for p in gt_paths])
    
    create_diagnostic_report(
        pred_positions, gt_positions,
        Path(args.output_dir),
        args.cluster_name
    )
