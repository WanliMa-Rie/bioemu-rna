"""RNA Ensemble Evaluation Metrics.

AlphaFlow-style metrics adapted for RNA using C4' backbone atoms.

Metrics:
- Pairwise RMSD: Mean pairwise RMSD within ensemble
- RMSF r: RMSF Pearson correlation with ground truth
- RMWD: Root Mean Wasserstein Distance
- MD PCA W2 / Joint PCA W2: Wasserstein-2 in PCA space
- PC sim > 0.5 %: Principal component similarity
- Weak/Transient contacts J: Contact pattern Jaccard indices
- Exposed residue J / MI rho: Exposure-based metrics (requires all-atom)
"""

from __future__ import annotations

import logging
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import pearsonr, spearmanr
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


# =============================================================================
# Utility Functions
# =============================================================================

def _to_numpy(x) -> np.ndarray:
    """Convert tensor to numpy if needed."""
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _kabsch_align(pos_ref: np.ndarray, pos_mobile: np.ndarray) -> np.ndarray:
    """Align pos_mobile to pos_ref using Kabsch algorithm.
    
    Args:
        pos_ref: (N, 3) reference positions
        pos_mobile: (N, 3) positions to align
        
    Returns:
        (N, 3) aligned positions
    """
    # Check for NaN/Inf in input
    if not np.all(np.isfinite(pos_ref)) or not np.all(np.isfinite(pos_mobile)):
        # Return unaligned if data is invalid
        return pos_mobile.copy()
    
    # Center both structures
    c_ref = pos_ref.mean(axis=0)
    c_mobile = pos_mobile.mean(axis=0)
    p_ref = pos_ref - c_ref
    p_mobile = pos_mobile - c_mobile
    
    # Compute correlation matrix
    H = p_mobile.T @ p_ref
    
    # SVD with error handling
    try:
        U, S, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        # SVD did not converge, return unaligned positions
        return pos_mobile.copy()
    
    # Compute optimal rotation
    R = Vt.T @ U.T
    
    # Handle reflection
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    
    # Apply rotation and translate
    aligned = p_mobile @ R + c_ref
    return aligned


def _compute_rmsd(pos1: np.ndarray, pos2: np.ndarray) -> float:
    """Compute RMSD between two aligned structures.
    
    Args:
        pos1, pos2: (N, 3) atom positions
        
    Returns:
        RMSD value in same units as input
    """
    diff = pos1 - pos2
    return np.sqrt((diff ** 2).sum() / len(pos1))


def _wasserstein_assignment(distmat: np.ndarray, p: int = 2) -> float:
    """Compute Wasserstein distance using Hungarian algorithm.
    
    Args:
        distmat: (N, N) distance matrix between two sets
        p: Power for Wasserstein-p distance
        
    Returns:
        Wasserstein-p distance
    """
    cost = distmat ** p
    row_ind, col_ind = linear_sum_assignment(cost)
    return (cost[row_ind, col_ind].mean()) ** (1.0 / p)


# =============================================================================
# Pairwise RMSD
# =============================================================================

def compute_pairwise_rmsd(
    positions: np.ndarray,
    align: bool = True,
    broadcast: bool = False,
) -> float:
    """Compute mean pairwise RMSD within an ensemble.
    
    Args:
        positions: (N_samples, L, 3) ensemble positions (C4' for RNA)
        align: Whether to use Kabsch alignment before RMSD
        broadcast: If True, return full matrix; if False, return mean
        
    Returns:
        Mean pairwise RMSD in same units as input (typically nm or Å)
    """
    positions = _to_numpy(positions)
    n_samples = positions.shape[0]
    
    if n_samples < 2:
        return 0.0
    
    # Filter out invalid positions (NaN) - position is valid if finite in ALL samples
    valid_mask = np.all(np.isfinite(positions), axis=(0, 2))  # (L,)
    if valid_mask.sum() < 3:
        return float('nan')
    
    positions = positions[:, valid_mask, :]  # (N_samples, L_valid, 3)
    
    rmsds = []
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            pos_i = positions[i]
            pos_j = positions[j]
            
            if align:
                pos_j = _kabsch_align(pos_i, pos_j)
            
            rmsd = _compute_rmsd(pos_i, pos_j)
            rmsds.append(rmsd)
    
    return float(np.mean(rmsds))


def compute_pairwise_rmsd_matrix(
    positions1: np.ndarray,
    positions2: np.ndarray,
    align: bool = True,
) -> np.ndarray:
    """Compute pairwise RMSD matrix between two ensembles.
    
    Args:
        positions1: (N1, L, 3) first ensemble
        positions2: (N2, L, 3) second ensemble
        align: Whether to use Kabsch alignment
        
    Returns:
        (N1, N2) RMSD matrix
    """
    positions1 = _to_numpy(positions1)
    positions2 = _to_numpy(positions2)
    
    n1, n2 = len(positions1), len(positions2)
    rmsd_matrix = np.zeros((n1, n2))
    
    for i in range(n1):
        for j in range(n2):
            pos_i = positions1[i]
            pos_j = positions2[j]
            
            valid = np.isfinite(pos_i).all(axis=-1) & np.isfinite(pos_j).all(axis=-1)
            if valid.sum() < 3:
                rmsd_matrix[i, j] = float('nan')
                continue
            
            pos_i = pos_i[valid]
            pos_j = pos_j[valid]
            
            if align:
                pos_j = _kabsch_align(pos_i, pos_j)
            
            rmsd_matrix[i, j] = _compute_rmsd(pos_i, pos_j)
    
    return rmsd_matrix


# =============================================================================
# RMSF (Root Mean Square Fluctuation)
# =============================================================================

def compute_rmsf(
    positions: np.ndarray,
    reference: Optional[np.ndarray] = None,
    align_to_ref: bool = True,
) -> np.ndarray:
    """Compute per-residue RMSF for an ensemble.
    
    RMSF (Root Mean Square Fluctuation) measures how much each residue moves
    around its average position across the ensemble. High RMSF = flexible region.
    
    Args:
        positions: (N_samples, L, 3) ensemble positions
        reference: (L, 3) optional reference for alignment (default: mean)
        align_to_ref: Whether to align each frame to reference
        
    Returns:
        (L,) RMSF per residue in same units as input
    """
    positions = _to_numpy(positions)
    n_samples, L, _ = positions.shape
    
    # Step 1: Compute reference (mean structure)
    if reference is None:
        reference = positions.mean(axis=0)  # (L, 3)
    else:
        reference = _to_numpy(reference)
    
    # Step 2: Align each frame to reference using Kabsch algorithm
    if align_to_ref:
        aligned = []
        for i in range(n_samples):
            pos_aligned = _kabsch_align(reference, positions[i])
            aligned.append(pos_aligned)
        positions = np.array(aligned)
    
    # Step 3: Recompute mean after alignment
    mean_pos = positions.mean(axis=0)  # (L, 3)
    
    # Step 4: Compute RMSF = sqrt(mean((x - mean_x)^2))
    # For each residue i: RMSF_i = sqrt(1/N * sum_j |pos_ij - mean_i|^2)
    deviations = positions - mean_pos[None, :, :]  # (N, L, 3)
    sq_dist = (deviations ** 2).sum(axis=-1)  # (N, L) - squared distance per residue
    rmsf = np.sqrt(sq_dist.mean(axis=0))  # (L,) - mean over samples, then sqrt
    
    return rmsf


def compute_rmsf_pearson(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
) -> float:
    """Compute Pearson correlation between predicted and GT RMSF profiles.
    
    This metric measures how well the model captures relative flexibility patterns:
    - r close to 1: Model correctly identifies which regions are flexible vs rigid
    - r close to 0: No correlation between predicted and true flexibility
    - r close to -1: Model has inverted flexibility (unlikely)
    
    Args:
        pred_positions: (N_pred, L, 3) predicted ensemble
        gt_positions: (N_gt, L, 3) ground truth ensemble
        
    Returns:
        Pearson correlation coefficient [-1, 1]
    """
    pred_positions = _to_numpy(pred_positions)
    gt_positions = _to_numpy(gt_positions)
    
    # Filter out invalid positions (NaN) - position is valid if finite in ALL samples
    pred_valid = np.all(np.isfinite(pred_positions), axis=(0, 2))  # (L,)
    gt_valid = np.all(np.isfinite(gt_positions), axis=(0, 2))  # (L,)
    valid_mask = pred_valid & gt_valid
    
    if valid_mask.sum() < 3:
        return float('nan')
    
    pred_positions = pred_positions[:, valid_mask, :]
    gt_positions = gt_positions[:, valid_mask, :]
    
    # Compute RMSF for both ensembles
    rmsf_pred = compute_rmsf(pred_positions)  # (L_valid,)
    rmsf_gt = compute_rmsf(gt_positions)  # (L_valid,)
    
    # Pearson correlation: how similar are the flexibility profiles?
    corr, _ = pearsonr(rmsf_pred, rmsf_gt)
    return float(corr)


# =============================================================================
# RMWD (Root Mean Wasserstein Distance)
# =============================================================================

def _compute_mean_covar(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-atom mean and covariance for ensemble.
    
    Args:
        positions: (N_samples, L, 3) ensemble positions
        
    Returns:
        mean: (L, 3) mean positions
        covar: (L, 3, 3) per-atom covariance matrices
    """
    N, L, _ = positions.shape
    mean = positions.mean(axis=0)  # (L, 3)
    centered = positions - mean[None, :, :]  # (N, L, 3)
    
    # Covariance per atom: (L, 3, 3)
    # covar[i] = E[(x - mu)(x - mu)^T] for atom i
    # = 1/N * sum_j (x_ij - mu_i)(x_ij - mu_i)^T
    covar = np.einsum('nli,nlj->lij', centered, centered) / N  # (L, 3, 3)
    
    return mean, covar


def _safe_sqrtm(M: np.ndarray) -> np.ndarray:
    """Compute matrix square root safely using eigendecomposition."""
    eigvals, eigvecs = np.linalg.eigh(M)  # Use eigh for symmetric matrices
    eigvals = np.maximum(eigvals, 0)  # Ensure non-negative
    sqrt_eigvals = np.sqrt(eigvals)
    return eigvecs @ np.diag(sqrt_eigvals) @ eigvecs.T


def compute_rmwd(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
) -> dict[str, float]:
    """Compute Root Mean Wasserstein Distance metrics.
    
    RMWD measures the 2-Wasserstein distance between Gaussian approximations
    of the per-atom distributions. It decomposes into:
    - Mean component: difference in average positions
    - Variance component: difference in flexibility (covariance)
    
    Args:
        pred_positions: (N_pred, L, 3) predicted ensemble
        gt_positions: (N_gt, L, 3) ground truth ensemble
        
    Returns:
        Dictionary with:
        - 'rmwd': Combined RMWD = sqrt(mean^2 + var^2)
        - 'rmwd_mean': Translation component
        - 'rmwd_var': Variance component
    """
    pred_positions = _to_numpy(pred_positions)
    gt_positions = _to_numpy(gt_positions)
    
    L_total = gt_positions.shape[1]  # 代表序列长度
    N_gt = gt_positions.shape[0]     # GT 结构数
    N_pred = pred_positions.shape[0] # 预测结构数
    
    # Filter out invalid positions (NaN) - use first sample to determine valid mask
    # A position is valid if it's finite in ALL samples
    pred_valid = np.all(np.isfinite(pred_positions), axis=(0, 2))  # (L,)
    gt_valid = np.all(np.isfinite(gt_positions), axis=(0, 2))  # (L,)
    valid_mask = pred_valid & gt_valid
    
    L_valid = valid_mask.sum()
    
    # Debug logging
    logger.debug(f"[RMWD] Rep seq length: {L_total}, Valid positions: {L_valid}/{L_total} ({100*L_valid/L_total:.1f}%), "
                 f"N_pred={N_pred}, N_gt={N_gt}")
    
    if L_valid < 3:
        logger.warning(f"[RMWD] Too few valid positions: {L_valid}/3 required")
        return {'rmwd': float('nan'), 'rmwd_mean': float('nan'), 'rmwd_var': float('nan')}
    
    # Apply mask to filter positions
    pred_positions = pred_positions[:, valid_mask, :]  # (N_pred, L_valid, 3)
    gt_positions = gt_positions[:, valid_mask, :]  # (N_gt, L_valid, 3)
    
    pred_mean, pred_covar = _compute_mean_covar(pred_positions)  # (L_valid, 3), (L_valid, 3, 3)
    gt_mean, gt_covar = _compute_mean_covar(gt_positions)
    
    L = pred_mean.shape[0]
    
    # Mean component: RMSD between average structures
    # W2_mean^2 = ||mu_pred - mu_gt||^2 averaged over atoms
    emd_mean_sq = np.sum((pred_mean - gt_mean) ** 2, axis=-1)  # (L,)
    rmwd_mean = np.sqrt(emd_mean_sq.mean())
    
    # Variance component: Wasserstein distance between Gaussians
    # For each atom, W2^2 = Tr(C1) + Tr(C2) - 2*Tr(sqrt(sqrt(C1)*C2*sqrt(C1)))
    # Simplified for symmetric positive definite: Tr(C1 + C2 - 2*sqrt(C1^{1/2} C2 C1^{1/2}))
    emd_var_sq = []
    for i in range(L):
        C1, C2 = pred_covar[i], gt_covar[i]
        try:
            # Compute sqrt(C1)
            sqrt_C1 = _safe_sqrtm(C1)
            # Compute sqrt(sqrt(C1) * C2 * sqrt(C1))
            middle = sqrt_C1 @ C2 @ sqrt_C1
            sqrt_middle = _safe_sqrtm(middle)
            # W2^2 = Tr(C1) + Tr(C2) - 2*Tr(sqrt_middle)
            var_term = np.trace(C1) + np.trace(C2) - 2 * np.trace(sqrt_middle)
            emd_var_sq.append(max(0, var_term))
        except:
            # Fallback: just use trace difference
            emd_var_sq.append(abs(np.trace(C1) - np.trace(C2)))
    
    rmwd_var = np.sqrt(np.mean(emd_var_sq))
    rmwd = np.sqrt(rmwd_mean**2 + rmwd_var**2)
    
    return {
        'rmwd': float(rmwd),
        'rmwd_mean': float(rmwd_mean),
        'rmwd_var': float(rmwd_var),
    }


# =============================================================================
# PCA-based Wasserstein Distance
# =============================================================================

def _get_pca_coords(positions: np.ndarray, n_components: int = None) -> tuple:
    """Compute PCA and project positions.
    
    Args:
        positions: (N_samples, L, 3) ensemble
        n_components: Number of PCA components (default: all)
        
    Returns:
        (pca_model, projected_coords)
    """
    N, L = positions.shape[0], positions.shape[1]
    # Flatten: (N, L*3)
    flat = positions.reshape(N, -1)
    
    # Handle NaN by replacing with mean
    valid_mask = np.isfinite(flat).all(axis=1)
    if valid_mask.sum() < 3:
        return None, None
    
    flat_valid = flat[valid_mask]
    
    if n_components is None:
        n_components = min(flat_valid.shape)
    
    pca = PCA(n_components=n_components)
    coords = pca.fit_transform(flat_valid)
    
    return pca, coords


def compute_pca_wasserstein(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
    mode: str = 'joint',
    n_components: int = 2,
) -> float:
    """Compute Wasserstein-2 distance in PCA space.
    
    Projects ensembles into PCA space and computes W2 distance between
    the projected distributions. This captures differences in essential
    dynamics/collective motions.
    
    Args:
        pred_positions: (N_pred, L, 3) predicted ensemble
        gt_positions: (N_gt, L, 3) ground truth ensemble
        mode: 'md' (GT PCA), 'pred' (pred PCA), or 'joint' (joint PCA)
        n_components: Number of PCA components to use
        
    Returns:
        W2 distance in PCA space (same units as input positions)
    """
    pred_positions = _to_numpy(pred_positions)
    gt_positions = _to_numpy(gt_positions)
    
    N_pred = pred_positions.shape[0]
    N_gt = gt_positions.shape[0]
    
    # Flatten positions: (N, L*3)
    pred_flat = pred_positions.reshape(N_pred, -1)
    gt_flat = gt_positions.reshape(N_gt, -1)
    
    # Fit PCA based on mode
    if mode == 'md':
        # Fit PCA on GT only, project both
        pca = PCA(n_components=min(n_components, min(gt_flat.shape)))
        gt_coords = pca.fit_transform(gt_flat)
        pred_coords = pca.transform(pred_flat)
    elif mode == 'pred':
        # Fit PCA on pred only, project both
        pca = PCA(n_components=min(n_components, min(pred_flat.shape)))
        pred_coords = pca.fit_transform(pred_flat)
        gt_coords = pca.transform(gt_flat)
    else:  # joint
        # Fit PCA on combined data, project both
        combined = np.concatenate([pred_flat, gt_flat])
        pca = PCA(n_components=min(n_components, min(combined.shape)))
        pca.fit(combined)
        pred_coords = pca.transform(pred_flat)
        gt_coords = pca.transform(gt_flat)
    
    # Subsample to matched size for W2 computation
    n_min = min(len(pred_coords), len(gt_coords))
    np.random.seed(42)
    if len(pred_coords) > n_min:
        idx = np.random.choice(len(pred_coords), n_min, replace=False)
        pred_coords = pred_coords[idx]
    if len(gt_coords) > n_min:
        idx = np.random.choice(len(gt_coords), n_min, replace=False)
        gt_coords = gt_coords[idx]
    
    # Compute pairwise distance matrix in PCA space
    dist_matrix = np.sqrt(np.sum((pred_coords[:, None] - gt_coords[None, :]) ** 2, axis=-1))
    
    # Wasserstein via Hungarian algorithm (optimal transport)
    w2 = _wasserstein_assignment(dist_matrix, p=2)
    
    return float(w2)


def compute_pc_cosine_similarity(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
) -> float:
    """Compute cosine similarity between first principal components.
    
    Args:
        pred_positions: (N_pred, L, 3) predicted ensemble
        gt_positions: (N_gt, L, 3) ground truth ensemble
        
    Returns:
        Absolute cosine similarity |cos(PC1_pred, PC1_gt)|
    """
    pred_positions = _to_numpy(pred_positions)
    gt_positions = _to_numpy(gt_positions)
    
    pred_pca, _ = _get_pca_coords(pred_positions)
    gt_pca, _ = _get_pca_coords(gt_positions)
    
    if pred_pca is None or gt_pca is None:
        return float('nan')
    
    # Get first principal component
    pc1_pred = pred_pca.components_[0]
    pc1_gt = gt_pca.components_[0]
    
    # Cosine similarity
    cos_sim = np.dot(pc1_pred, pc1_gt) / (np.linalg.norm(pc1_pred) * np.linalg.norm(pc1_gt))
    
    return float(abs(cos_sim))


# =============================================================================
# Contact-based Metrics
# =============================================================================

def _compute_contact_matrix(positions: np.ndarray, threshold: float = 8.0) -> np.ndarray:
    """Compute contact probability matrix for ensemble.
    
    Args:
        positions: (N_samples, L, 3) ensemble positions
        threshold: Contact distance threshold in same units as positions
        
    Returns:
        (L, L) contact probability matrix
    """
    N, L, _ = positions.shape
    
    contact_sum = np.zeros((L, L))
    count = 0
    
    for i in range(N):
        pos = positions[i]
        if not np.isfinite(pos).all():
            continue
        
        # Pairwise distances
        diff = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=-1))
        
        contact_sum += (dist < threshold).astype(float)
        count += 1
    
    if count == 0:
        return np.zeros((L, L))
    
    return contact_sum / count


def compute_contact_jaccard(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
    reference_positions: Optional[np.ndarray] = None,
    contact_threshold: float = 8.0,
    mode: str = 'weak',
) -> float:
    """Compute Jaccard index for contact patterns.
    
    Args:
        pred_positions: (N_pred, L_pred, 3) predicted ensemble
        gt_positions: (N_gt, L_gt, 3) ground truth ensemble
        reference_positions: (L_ref, 3) reference/crystal structure (for weak/transient)
        contact_threshold: Distance threshold for contacts (Angstrom)
        mode: 'weak' (crystal contact + <90% freq) or 'transient' (non-crystal + >10% freq)
        
    Returns:
        Jaccard index [0, 1]
    """
    pred_positions = _to_numpy(pred_positions)
    gt_positions = _to_numpy(gt_positions)
    
    # Handle length mismatch
    L_pred = pred_positions.shape[1]
    L_gt = gt_positions.shape[1]
    L_common = min(L_pred, L_gt)
    
    if reference_positions is not None:
        reference_positions = _to_numpy(reference_positions)
        L_common = min(L_common, len(reference_positions))
        reference_positions = reference_positions[:L_common]
    
    pred_positions = pred_positions[:, :L_common, :]
    gt_positions = gt_positions[:, :L_common, :]
    
    # Compute contact probabilities
    pred_contact = _compute_contact_matrix(pred_positions, contact_threshold)
    gt_contact = _compute_contact_matrix(gt_positions, contact_threshold)
    
    # Get reference contact matrix (crystal/static)
    if reference_positions is not None:
        reference_positions = _to_numpy(reference_positions)
        diff = reference_positions[:, None, :] - reference_positions[None, :, :]
        dist = np.sqrt((diff ** 2).sum(axis=-1))
        crystal_contact = dist < contact_threshold
    else:
        # Use first frame of GT as reference
        crystal_contact = gt_contact > 0.5
    
    if mode == 'weak':
        # Weak contacts: crystal contact AND frequency < 90%
        gt_mask = crystal_contact & (gt_contact < 0.9)
        pred_mask = crystal_contact & (pred_contact < 0.9)
    elif mode == 'transient':
        # Transient contacts: NOT crystal contact AND frequency > 10%
        gt_mask = (~crystal_contact) & (gt_contact > 0.1)
        pred_mask = (~crystal_contact) & (pred_contact > 0.1)
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    # Jaccard index
    intersection = (gt_mask & pred_mask).sum()
    union = (gt_mask | pred_mask).sum()
    
    if union == 0:
        return float('nan')
    
    return float(intersection / union)


# =============================================================================
# SASA-based Metrics (requires all-atom)
# =============================================================================

def compute_exposure_jaccard(
    pred_sasa: np.ndarray,
    gt_sasa: np.ndarray,
    crystal_sasa: Optional[np.ndarray] = None,
    threshold: float = 0.02,
) -> float:
    """Compute Jaccard index for exposed residues.
    
    Requires SASA (Solvent Accessible Surface Area) computed on all-atom structures.
    
    Args:
        pred_sasa: (N_pred, L) predicted SASA per residue
        gt_sasa: (N_gt, L) ground truth SASA
        crystal_sasa: (L,) reference crystal SASA
        threshold: SASA threshold for "buried" classification
        
    Returns:
        Jaccard index for buried->exposed transitions
    """
    pred_sasa = _to_numpy(pred_sasa)
    gt_sasa = _to_numpy(gt_sasa)
    
    # Which residues are buried in crystal?
    if crystal_sasa is not None:
        buried = _to_numpy(crystal_sasa) < threshold
    else:
        # Use mean of GT as proxy
        buried = gt_sasa.mean(axis=0) < threshold
    
    # Probability of being exposed (SASA > threshold)
    pred_exposed_prob = (pred_sasa > threshold).mean(axis=0)
    gt_exposed_prob = (gt_sasa > threshold).mean(axis=0)
    
    # Only consider residues that are buried in crystal
    # and become exposed with >10% probability
    pred_mask = buried & (pred_exposed_prob > 0.1)
    gt_mask = buried & (gt_exposed_prob > 0.1)
    
    intersection = (pred_mask & gt_mask).sum()
    union = (pred_mask | gt_mask).sum()
    
    if union == 0:
        return float('nan')
    
    return float(intersection / union)


def _compute_exposure_mi(sasa: np.ndarray, threshold: float = 0.02) -> np.ndarray:
    """Compute mutual information matrix for exposure patterns.
    
    Args:
        sasa: (N_samples, L) SASA values
        threshold: SASA threshold for binary classification
        
    Returns:
        (L, L) mutual information matrix
    """
    exposed = sasa > threshold  # (N, L) boolean
    N, L = exposed.shape
    
    # Compute joint probabilities
    joint_probs = np.zeros((L, L, 2, 2))
    
    for i in range(L):
        for j in range(L):
            for a in [0, 1]:
                for b in [0, 1]:
                    joint_probs[i, j, a, b] = (
                        (exposed[:, i] == a) & (exposed[:, j] == b)
                    ).mean()
    
    # Marginal probabilities
    marginal = np.stack([1 - exposed.mean(axis=0), exposed.mean(axis=0)], axis=-1)
    
    # Independent probabilities
    indep_probs = marginal[None, :, None, :] * marginal[:, None, :, None]
    
    # Mutual information
    with np.errstate(divide='ignore', invalid='ignore'):
        mi = np.nansum(joint_probs * np.log(joint_probs / indep_probs), axis=(-1, -2))
    
    # Zero out diagonal
    np.fill_diagonal(mi, 0)
    
    return mi


def compute_exposure_mi_correlation(
    pred_sasa: np.ndarray,
    gt_sasa: np.ndarray,
    threshold: float = 0.02,
) -> float:
    """Compute Spearman correlation between exposure MI matrices.
    
    Args:
        pred_sasa: (N_pred, L) predicted SASA
        gt_sasa: (N_gt, L) ground truth SASA
        threshold: SASA threshold
        
    Returns:
        Spearman correlation coefficient
    """
    pred_mi = _compute_exposure_mi(pred_sasa, threshold)
    gt_mi = _compute_exposure_mi(gt_sasa, threshold)
    
    # Flatten and compute correlation
    pred_flat = pred_mi.flatten()
    gt_flat = gt_mi.flatten()
    
    valid = np.isfinite(pred_flat) & np.isfinite(gt_flat)
    if valid.sum() < 3:
        return float('nan')
    
    corr, _ = spearmanr(pred_flat[valid], gt_flat[valid])
    return float(corr)


# =============================================================================
# Full Ensemble Analysis
# =============================================================================

def analyze_ensemble(
    pred_positions: np.ndarray,
    gt_positions: np.ndarray,
    reference_positions: Optional[np.ndarray] = None,
    pred_sasa: Optional[np.ndarray] = None,
    gt_sasa: Optional[np.ndarray] = None,
    crystal_sasa: Optional[np.ndarray] = None,
    contact_threshold: float = 8.0,
) -> dict[str, float]:
    """Compute all ensemble metrics.
    
    Args:
        pred_positions: (N_pred, L, 3) predicted C4' positions
        gt_positions: (N_gt, L, 3) ground truth C4' positions
        reference_positions: (L, 3) reference/crystal structure
        pred_sasa: (N_pred, L) predicted SASA (optional, for exposure metrics)
        gt_sasa: (N_gt, L) ground truth SASA (optional)
        crystal_sasa: (L,) crystal SASA (optional)
        contact_threshold: Distance threshold for contacts
        
    Returns:
        Dictionary with all metrics
    """
    pred_positions = _to_numpy(pred_positions)
    gt_positions = _to_numpy(gt_positions)
    
    results = {}
    
    # Pairwise RMSD
    results['pred_pairwise_rmsd'] = compute_pairwise_rmsd(pred_positions)
    results['gt_pairwise_rmsd'] = compute_pairwise_rmsd(gt_positions)
    
    # RMSF correlation
    results['rmsf_pearson'] = compute_rmsf_pearson(pred_positions, gt_positions)
    
    # RMWD
    rmwd_results = compute_rmwd(pred_positions, gt_positions)
    results.update(rmwd_results)
    
    # PCA Wasserstein
    results['md_pca_w2'] = compute_pca_wasserstein(pred_positions, gt_positions, mode='md')
    results['joint_pca_w2'] = compute_pca_wasserstein(pred_positions, gt_positions, mode='joint')
    
    # PC similarity
    results['pc_cosine_sim'] = compute_pc_cosine_similarity(pred_positions, gt_positions)
    
    # Contact metrics
    results['weak_contacts_jaccard'] = compute_contact_jaccard(
        pred_positions, gt_positions, reference_positions,
        contact_threshold, mode='weak'
    )
    results['transient_contacts_jaccard'] = compute_contact_jaccard(
        pred_positions, gt_positions, reference_positions,
        contact_threshold, mode='transient'
    )
    
    # SASA-based metrics (if available)
    if pred_sasa is not None and gt_sasa is not None:
        results['exposed_residue_jaccard'] = compute_exposure_jaccard(
            pred_sasa, gt_sasa, crystal_sasa
        )
        results['exposure_mi_spearman'] = compute_exposure_mi_correlation(
            pred_sasa, gt_sasa
        )
    
    return results


def aggregate_results(results_list: list[dict[str, float]]) -> dict[str, float]:
    """Aggregate metrics from multiple clusters.
    
    Args:
        results_list: List of per-cluster metric dictionaries
        
    Returns:
        Dictionary with median values for each metric
    """
    all_metrics = {}
    
    for results in results_list:
        for key, value in results.items():
            # Skip non-numeric values (like cluster_id, error messages)
            # Include numpy scalar types (np.float64, etc.)
            if not isinstance(value, (int, float, np.floating, np.integer)):
                continue
            if key not in all_metrics:
                all_metrics[key] = []
            try:
                if np.isfinite(value):
                    all_metrics[key].append(float(value))
            except (TypeError, ValueError):
                continue
    
    aggregated = {}
    for key, values in all_metrics.items():
        if values:
            aggregated[key + '_median'] = float(np.median(values))
            aggregated[key + '_mean'] = float(np.mean(values))
            aggregated[key + '_std'] = float(np.std(values))
            aggregated[key + '_n'] = len(values)
    
    # Special: PC sim > 0.5 percentage
    pc_sims = all_metrics.get('pc_cosine_sim', [])
    if pc_sims:
        aggregated['pc_sim_gt_0.5_pct'] = 100.0 * sum(1 for x in pc_sims if x > 0.5) / len(pc_sims)
    
    return aggregated
