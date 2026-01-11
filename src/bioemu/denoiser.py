# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
from typing import cast

import numpy as np
import torch
from torch_geometric.data.batch import Batch

from .chemgraph import ChemGraph
from .sde_lib import SDE, CosineVPSDE, LinearVPSDE, BaseVPSDE
from .so3_sde import SO3SDE, apply_rotvec_to_rotmat, rot_vf

TwoBatches = tuple[Batch, Batch]


class EulerMaruyamaPredictor:
    """Euler-Maruyama predictor."""

    def __init__(
        self,
        *,
        corruption: SDE,
        noise_weight: float = 1.0,
        marginal_concentration_factor: float = 1.0,
    ):
        """
        Args:
            noise_weight: A scalar factor applied to the noise during each update. The parameter controls the stochasticity of the integrator. A value of 1.0 is the
            standard Euler Maruyama integration scheme whilst a value of 0.0 is the probability flow ODE.
            marginal_concentration_factor: A scalar factor that controls the concentration of the sampled data distribution. The sampler targets p(x)^{MCF} where p(x)
            is the data distribution. A value of 1.0 is the standard Euler Maruyama / probability flow ODE integration.

            See feynman/projects/diffusion/sampling/samplers_readme.md for more details.

        """
        self.corruption = corruption
        self.noise_weight = noise_weight
        self.marginal_concentration_factor = marginal_concentration_factor

    def reverse_drift_and_diffusion(
        self, *, x: torch.Tensor, t: torch.Tensor, batch_idx: torch.LongTensor, score: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:

        score_weight = 0.5 * self.marginal_concentration_factor * (1 + self.noise_weight**2)
        drift, diffusion = self.corruption.sde(x=x, t=t, batch_idx=batch_idx)
        drift = drift - diffusion**2 * score * score_weight
        return drift, diffusion

    def update_given_drift_and_diffusion(
        self,
        *,
        x: torch.Tensor,
        dt: torch.Tensor,
        drift: torch.Tensor,
        diffusion: torch.Tensor,
    ) -> TwoBatches:
        z = torch.randn_like(drift)

        # Update to next step using either special update for SDEs on SO(3) or standard update.
        if isinstance(self.corruption, SO3SDE):
            mean = apply_rotvec_to_rotmat(x, drift * dt, tol=self.corruption.tol)
            sample = apply_rotvec_to_rotmat(
                mean,
                self.noise_weight * diffusion * torch.sqrt(dt.abs()) * z,
                tol=self.corruption.tol,
            )
        else:
            mean = x + drift * dt
            sample = mean + self.noise_weight * diffusion * torch.sqrt(dt.abs()) * z
        return sample, mean

    def update_given_score(
        self,
        *,
        x: torch.Tensor,
        t: torch.Tensor,
        dt: torch.Tensor,
        batch_idx: torch.LongTensor,
        score: torch.Tensor,
    ) -> TwoBatches:

        # Set up different coefficients and terms.
        drift, diffusion = self.reverse_drift_and_diffusion(
            x=x, t=t, batch_idx=batch_idx, score=score
        )

        # Update to next step using either special update for SDEs on SO(3) or standard update.
        return self.update_given_drift_and_diffusion(
            x=x,
            dt=dt,
            drift=drift,
            diffusion=diffusion,
        )

    def forward_sde_step(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        dt: torch.Tensor,
        batch_idx: torch.LongTensor,
    ) -> TwoBatches:
        """Update to next step using either special update for SDEs on SO(3) or standard update.
        Handles both SO(3) and Euclidean updates."""

        drift, diffusion = self.corruption.sde(x=x, t=t, batch_idx=batch_idx)
        # Update to next step using either special update for SDEs on SO(3) or standard update.
        return self.update_given_drift_and_diffusion(x=x, dt=dt, drift=drift, diffusion=diffusion)


def build_cholesky_3x3_for_sampling(L_params: torch.Tensor) -> torch.Tensor:
    """Build 3x3 lower triangular Cholesky matrices from 6-dim parameters.
    
    This is a copy of the function from gaussian_loss.py for use in sampling.
    
    Args:
        L_params: [..., 6] parameter vectors
        
    Returns:
        L: [..., 3, 3] lower triangular matrices with positive diagonal
    """
    import torch.nn.functional as F
    *batch_dims, _ = L_params.shape
    L = torch.zeros(*batch_dims, 3, 3, device=L_params.device, dtype=L_params.dtype)
    
    L[..., 0, 0] = F.softplus(L_params[..., 0]) + 1e-4
    L[..., 1, 0] = L_params[..., 1]
    L[..., 1, 1] = F.softplus(L_params[..., 2]) + 1e-4
    L[..., 2, 0] = L_params[..., 3]
    L[..., 2, 1] = L_params[..., 4]
    L[..., 2, 2] = F.softplus(L_params[..., 5]) + 1e-4
    
    return L


class PreconditionedEulerMaruyamaPredictor:
    """Preconditioned Euler-Maruyama predictor for Riemannian sampling.
    
    Uses the learned covariance (L_local, C_global) to inject anisotropic,
    correlated noise during the Langevin dynamics sampling process.
    
    Position update:
        x_{t-dt} = x_t + drift * dt + L_local @ sqrt(C_global) @ noise * sqrt(dt)
    
    Rotation update: Standard isotropic (unchanged from EulerMaruyamaPredictor)
    """
    
    def __init__(
        self,
        *,
        corruption: SDE,
        noise_weight: float = 1.0,
        marginal_concentration_factor: float = 1.0,
    ):
        self.corruption = corruption
        self.noise_weight = noise_weight
        self.marginal_concentration_factor = marginal_concentration_factor
    
    def reverse_drift_and_diffusion(
        self, *, x: torch.Tensor, t: torch.Tensor, batch_idx: torch.LongTensor, score: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute reverse drift and diffusion."""
        score_weight = 0.5 * self.marginal_concentration_factor * (1 + self.noise_weight**2)
        drift, diffusion = self.corruption.sde(x=x, t=t, batch_idx=batch_idx)
        drift = drift - diffusion**2 * score * score_weight
        return drift, diffusion
    
    def preconditioned_update_for_position(
        self,
        *,
        x: torch.Tensor,           # [N, 3] positions (sparse)
        dt: torch.Tensor,          # scalar dt
        drift: torch.Tensor,       # [N, 3]
        diffusion: torch.Tensor,   # [N,] or [N, 3]
        L_local_params: torch.Tensor,  # [N, 6] Cholesky params (sparse)
        C_global: torch.Tensor,        # [B, L, L] correlation matrix (dense)
        dense_mask: torch.Tensor,      # [B, L] mask for dense->sparse
        batch_idx: torch.LongTensor,   # [N,] for sparse->dense
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Preconditioned position update using learned covariance.
        
        The key formula is:
            noise_precond = L_local @ (sqrt(C_global) @ z)
        
        where z ~ N(0, I) and the noise becomes correlated with covariance Σ.
        
        Returns:
            sample: [N, 3] updated positions
            mean: [N, 3] mean (without noise)
        """
        from torch_geometric.utils import to_dense_batch
        
        B = C_global.shape[0]
        L = C_global.shape[1]
        N = x.shape[0]
        device = x.device
        dtype = x.dtype
        
        # Step 1: Convert to dense format
        x_dense, _ = to_dense_batch(x, batch_idx)  # [B, L, 3]
        drift_dense, _ = to_dense_batch(drift, batch_idx)  # [B, L, 3]
        L_params_dense, _ = to_dense_batch(L_local_params, batch_idx)  # [B, L, 6]
        
        # Step 2: Build local Cholesky factors
        L_local = build_cholesky_3x3_for_sampling(L_params_dense)  # [B, L, 3, 3]
        
        # Step 3: Compute sqrt(C_global) via Cholesky
        # Add jitter for numerical stability
        C_global_reg = C_global + 0.01 * torch.eye(L, device=device, dtype=dtype)
        try:
            U_global = torch.linalg.cholesky(C_global_reg)  # [B, L, L]
        except RuntimeError:
            # Fallback to identity
            U_global = torch.eye(L, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
        
        # Step 4: Generate and transform noise
        # z ~ N(0, I), shape [B, L, 3]
        z = torch.randn(B, L, 3, device=device, dtype=dtype)
        
        # Global correlation: U_global @ z  (applied per spatial dimension)
        # z: [B, L, 3], U_global: [B, L, L]
        # Result: [B, L, 3] where each column is correlated by U_global
        z_global = torch.bmm(U_global, z)  # [B, L, 3]
        
        # Local anisotropy: L_local @ z_global for each residue
        # L_local: [B, L, 3, 3], z_global: [B, L, 3]
        z_precond = torch.matmul(L_local, z_global.unsqueeze(-1)).squeeze(-1)  # [B, L, 3]
        
        # Step 5: Apply diffusion scaling
        if diffusion.dim() == 1:
            diff_dense, _ = to_dense_batch(diffusion, batch_idx)  # [B, L]
            diff_scale = diff_dense.unsqueeze(-1)  # [B, L, 1]
        else:
            diff_dense, _ = to_dense_batch(diffusion, batch_idx)
            diff_scale = diff_dense  # [B, L, 3]
        
        # Step 6: Compute mean and sample
        mean_dense = x_dense + drift_dense * dt
        sample_dense = mean_dense + self.noise_weight * diff_scale * torch.sqrt(dt.abs()) * z_precond
        
        # Step 7: Convert back to sparse format
        mask = dense_mask.bool()  # [B, L]
        mean = mean_dense[mask]  # [N, 3]
        sample = sample_dense[mask]  # [N, 3]
        
        return sample, mean
    
    def update_given_score_and_variance(
        self,
        *,
        x: torch.Tensor,           # [N, 3] positions
        t: torch.Tensor,           # [B,] timesteps
        dt: torch.Tensor,          # scalar
        batch_idx: torch.LongTensor,
        score: torch.Tensor,       # [N, 3] position score
        L_local_params: torch.Tensor,  # [N, 6]
        C_global: torch.Tensor,        # [B, L, L]
        dense_mask: torch.Tensor,      # [B, L]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Update positions using preconditioned noise."""
        drift, diffusion = self.reverse_drift_and_diffusion(
            x=x, t=t, batch_idx=batch_idx, score=score
        )
        
        return self.preconditioned_update_for_position(
            x=x,
            dt=dt,
            drift=drift,
            diffusion=diffusion,
            L_local_params=L_local_params,
            C_global=C_global,
            dense_mask=dense_mask,
            batch_idx=batch_idx,
        )


def get_score(
    batch: ChemGraph, 
    sdes: dict[str, SDE], 
    score_model: torch.nn.Module, 
    t: torch.Tensor,
    sc_pos: torch.Tensor | None = None,  # NEW: Self-conditioning positions [N, 3]
) -> dict[str, torch.Tensor]:
    """
    Calculate predicted score for the batch.
    
    Supports two model output formats:
    1. Legacy format: model outputs "pos" (epsilon) and "node_orientations" (axis-angle)
    2. New x0 format: model outputs "x0_pos" and "x0_rot", score computed from predicted x0

    Args:
        batch: Batch of corrupted data.
        sdes: SDEs.
        score_model: Score model.  The score model is parametrized to predict a multiple of the score.
          This function converts the score model output to a score.
        t: Diffusion timestep. Shape [batch_size,]
        sc_pos: Optional self-conditioning positions from previous prediction.
        
    Returns:
        Dictionary with at least "pos" and "node_orientations" score tensors.
        If model predicts variance, also includes "L_local_params", "C_global", "dense_mask".
    """
    model_output = score_model(batch, t, sc_pos=sc_pos)
    
    assert isinstance(sdes["node_orientations"], SO3SDE)
    pos_sde = sdes["pos"]
    node_times = t[batch.batch]  # [N,]
    
    # Check which output format the model uses
    if "x0_pos" in model_output and "x0_rot" in model_output:
        # New SE3-diffusion style: model predicts denoised x0, compute score from x0
        pred_x0_pos = model_output["x0_pos"]  # [N, 3]
        pred_x0_rot = model_output["x0_rot"]  # [N, 3, 3]
        
        # Compute translation score: score = -(x_t - alpha_t * x_0) / sigma_t
        alpha_t, sigma_t = pos_sde.mean_coeff_and_std(x=batch.pos, t=node_times, batch_idx=None)
        pos_score = -(batch.pos - alpha_t * pred_x0_pos) / (sigma_t + 1e-8)
        
        # Compute rotation score from vector field
        # rot_vf(R0_hat, Rt) gives the tangent vector from R0_hat to Rt
        pred_rot_vf = rot_vf(pred_x0_rot, batch.node_orientations)  # [N, 3]
        node_orientations_score = sdes["node_orientations"].compute_score(
            rotation_vectors=pred_rot_vf,
            t=node_times,
            batch_idx=batch.batch,
        )  # [N, 3]
        
    else:
        # Legacy format: model outputs epsilon and axis-angle directly
        # Score is in axis angle representation [N,3] (vector is along axis of rotation, vector length
        # is rotation angle in radians).
        node_orientations_score = (
            model_output["node_orientations"]
            * sdes["node_orientations"].get_score_scaling(t, batch_idx=batch.batch)[:, None]
        )

        _, sigma_t = pos_sde.mean_coeff_and_std(x=batch.pos, t=t, batch_idx=batch.batch)
        pos_score = model_output["pos"] / (sigma_t + 1e-8)  # True Score = -ε/σ

    result = {"node_orientations": node_orientations_score, "pos": pos_score}
    
    # Pass through variance parameters if present (for Gaussian distribution score)
    for key in ["L_local_params", "C_global", "dense_mask"]:
        if key in model_output:
            result[key] = model_output[key]
    if "torsion_angles" in model_output:
        result["torsion_angles"] = model_output["torsion_angles"]
    
    # Also pass through x0 predictions if available (for self-conditioning)
    if "x0_pos" in model_output:
        result["x0_pos"] = model_output["x0_pos"]
    if "x0_rot" in model_output:
        result["x0_rot"] = model_output["x0_rot"]
    
    return result


def heun_denoiser(
    *,
    sdes: dict[str, SDE],
    N: int,
    eps_t: float,
    max_t: float,
    device: torch.device,
    batch: Batch,
    score_model: torch.nn.Module,
    noise: float,
) -> ChemGraph:
    """Sample from prior and then denoise."""

    batch = batch.to(device)
    if isinstance(score_model, torch.nn.Module):
        # permits unit-testing with dummy model
        score_model = score_model.to(device)
    assert isinstance(sdes["node_orientations"], torch.nn.Module)  # shut up mypy
    sdes["node_orientations"] = sdes["node_orientations"].to(device)
    batch = batch.replace(
        pos=sdes["pos"].prior_sampling(batch.pos.shape, device=device),
        node_orientations=sdes["node_orientations"].prior_sampling(
            batch.node_orientations.shape, device=device
        ),
    )

    ts_min = 0.0
    ts_max = 1.0
    timesteps = torch.linspace(max_t, eps_t, N, device=device)
    dt = -torch.tensor((max_t - eps_t) / (N - 1)).to(device)
    fields = list(sdes.keys())
    predictors = {
        name: EulerMaruyamaPredictor(
            corruption=sde, noise_weight=0.0, marginal_concentration_factor=1.0
        )
        for name, sde in sdes.items()
    }
    noisers = {
        name: EulerMaruyamaPredictor(
            corruption=sde, noise_weight=1.0, marginal_concentration_factor=1.0
        )
        for name, sde in sdes.items()
    }
    batch_size = batch.num_graphs

    for i in range(N):
        # Set the timestep
        t = torch.full((batch_size,), timesteps[i], device=device)
        t_next = t + dt  # dt is negative; t_next is slightly less noisy than t.

        # Select temporarily increased noise level t_hat.
        # To be more general than Algorithm 2 in Karras et al. we select a time step between the
        # current and the previous t.
        t_hat = t - noise * dt if (i > 0 and t[0] > ts_min and t[0] < ts_max) else t

        # Apply noise.
        vals_hat = {}
        for field in fields:
            vals_hat[field] = noisers[field].forward_sde_step(
                x=batch[field], t=t, dt=(t_hat - t)[0], batch_idx=batch.batch
            )[0]
        batch_hat = batch.replace(**vals_hat)

        score = get_score(batch=batch_hat, t=t_hat, score_model=score_model, sdes=sdes)

        # First-order denoising step from t_hat to t_next.
        drift_hat = {}
        for field in fields:
            drift_hat[field], _ = predictors[field].reverse_drift_and_diffusion(
                x=batch_hat[field], t=t_hat, batch_idx=batch.batch, score=score[field]
            )

        for field in fields:
            batch[field] = predictors[field].update_given_drift_and_diffusion(
                x=batch_hat[field],
                dt=(t_next - t_hat)[0],
                drift=drift_hat[field],
                diffusion=0.0,
            )[0]

        # Apply 2nd order correction.
        if t_next[0] > 0.0:
            score = get_score(batch=batch, t=t_next, score_model=score_model, sdes=sdes)

            drifts = {}
            avg_drift = {}
            for field in fields:
                drifts[field], _ = predictors[field].reverse_drift_and_diffusion(
                    x=batch[field], t=t_next, batch_idx=batch.batch, score=score[field]
                )

                avg_drift[field] = (drifts[field] + drift_hat[field]) / 2
            for field in fields:
                batch[field] = (
                    0.0
                    + predictors[field].update_given_drift_and_diffusion(
                        x=batch_hat[field],
                        dt=(t_next - t_hat)[0],
                        drift=avg_drift[field],
                        diffusion=0.0,
                    )[0]
                )

    return batch


def _t_from_lambda_cosine(sde: CosineVPSDE, lambda_t: torch.Tensor) -> torch.Tensor:
    """
    Used for DPMsolver with cosine schedule. 
    https://arxiv.org/abs/2206.00927 Appendix Section D.4
    """
    f_lambda = -1 / 2 * torch.log(torch.exp(-2 * lambda_t) + 1)
    exponent = f_lambda + torch.log(torch.cos(torch.tensor(np.pi * sde.s / 2 / (1 + sde.s))))
    t_lambda = 2 * (1 + sde.s) / np.pi * torch.acos(torch.exp(exponent)) - sde.s
    return t_lambda


def _t_from_lambda_linear(sde: LinearVPSDE, lambda_t: torch.Tensor) -> torch.Tensor:
    """
    Used for DPMsolver with linear schedule.
    
    For linear schedule: alpha(t) = exp(-0.5 * (beta_min*t + 0.5*(beta_max-beta_min)*t^2))
                         sigma(t) = sqrt(1 - alpha(t)^2)
                         lambda(t) = log(alpha/sigma)
    
    We need to invert this numerically using binary search since there's no closed form.
    """
    device = lambda_t.device
    dtype = lambda_t.dtype
    
    # Binary search to find t given lambda
    t_low = torch.zeros_like(lambda_t)
    t_high = torch.ones_like(lambda_t)
    
    for _ in range(50):  # 50 iterations gives high precision
        t_mid = (t_low + t_high) / 2
        # Compute lambda at t_mid
        integral = sde.beta_min * t_mid + 0.5 * (sde.beta_max - sde.beta_min) * t_mid ** 2
        alpha_mid = torch.exp(-0.5 * integral)
        sigma_mid = torch.sqrt(torch.clamp(1.0 - alpha_mid ** 2, min=1e-10))
        lambda_mid = torch.log(alpha_mid / sigma_mid)
        
        # Update bounds
        # lambda is monotonically decreasing with t
        mask = lambda_mid > lambda_t
        t_low = torch.where(mask, t_mid, t_low)
        t_high = torch.where(mask, t_high, t_mid)
    
    return (t_low + t_high) / 2


def _t_from_lambda(sde: BaseVPSDE, lambda_t: torch.Tensor) -> torch.Tensor:
    """
    Generic dispatcher for t_from_lambda based on SDE type.
    """
    if isinstance(sde, CosineVPSDE):
        return _t_from_lambda_cosine(sde, lambda_t)
    elif isinstance(sde, LinearVPSDE):
        return _t_from_lambda_linear(sde, lambda_t)
    else:
        raise ValueError(f"Unsupported SDE type: {type(sde)}")


def dpm_solver(
    sdes: dict[str, SDE],
    batch: Batch,
    N: int,
    score_model: torch.nn.Module,
    max_t: float,
    eps_t: float,
    device: torch.device,
    record_grad_steps: set[int] = set(),
    noise: float = 0.0,
) -> ChemGraph:

    """
    Implements the DPM solver for the VPSDE, with the Cosine noise schedule.
    Following this paper: https://arxiv.org/abs/2206.00927 Algorithm 1 DPM-Solver-2.
    DPM solver is used only for positions, not node orientations.
    """
    grad_is_enabled = torch.is_grad_enabled()
    assert isinstance(batch, ChemGraph)
    assert max_t < 1.0

    batch = batch.to(device)
    if isinstance(score_model, torch.nn.Module):
        # permits unit-testing with dummy model
        score_model = score_model.to(device)
    pos_sde = sdes["pos"]
    assert isinstance(pos_sde, BaseVPSDE), f"pos SDE must be BaseVPSDE, got {type(pos_sde)}"

    batch = batch.replace(
        pos=sdes["pos"].prior_sampling(batch.pos.shape, device=device),
        node_orientations=sdes["node_orientations"].prior_sampling(
            batch.node_orientations.shape, device=device
        ),
    )
    batch = cast(ChemGraph, batch)  # help out mypy/linter

    so3_sde = sdes["node_orientations"]
    assert isinstance(so3_sde, SO3SDE)
    so3_sde.to(device)

    timesteps = torch.linspace(max_t, eps_t, N, device=device)
    dt = -torch.tensor((max_t - eps_t) / (N - 1)).to(device)
    ts_min = 0.0
    ts_max = 1.0
    fields = list(sdes.keys())
    noisers = {
        name: EulerMaruyamaPredictor(
            corruption=sde, noise_weight=1.0, marginal_concentration_factor=1.0
        )
        for name, sde in sdes.items()
    }
    import logging
    logger = logging.getLogger(__name__)
    
    log_every = max(1, N // 10)
    
    # # === DIAGNOSTIC: Initial state ===
    # logger.info(f"[DPM Solver] Starting: N={N}, t=[{max_t:.3f} -> {eps_t:.3f}], noise={noise}")
    # logger.info(f"[DPM Solver] Initial pos: std={batch.pos.std():.2f}, range=[{batch.pos.min():.1f}, {batch.pos.max():.1f}]")
    
    # Self-conditioning tracking: check if model supports it
    use_self_conditioning = getattr(score_model, 'self_conditioning', False)
    if hasattr(score_model, 'model_nn'):
        use_self_conditioning = getattr(score_model.model_nn, 'self_conditioning', False)
    sc_pos = None  # Will be updated with model predictions after each step
    
    for i in range(N - 1):
        t = torch.full((batch.num_graphs,), timesteps[i], device=device)
        t_hat = t - noise * dt if (i > 0 and t[0] > ts_min and t[0] < ts_max) else t

        # Apply noise.
        vals_hat = {}
        for field in fields:
            vals_hat[field] = noisers[field].forward_sde_step(
                x=batch[field], t=t, dt=(t_hat - t)[0], batch_idx=batch.batch
            )[0]
        batch_hat = batch.replace(**vals_hat)

        batch_idx = batch_hat.batch
        # t_{i-1} in the algorithm is the current t
        alpha_t, sigma_t = pos_sde.mean_coeff_and_std(x=batch.pos, t=t_hat, batch_idx=batch_idx)
        lambda_t = torch.log(alpha_t / sigma_t)
        alpha_t_next, sigma_t_next = pos_sde.mean_coeff_and_std(
            x=batch.pos, t=t + dt, batch_idx=batch_idx
        )
        lambda_t_next = torch.log(alpha_t_next / sigma_t_next)

        # Evaluate score (returns TRUE score) with self-conditioning if enabled
        with torch.set_grad_enabled(grad_is_enabled and (i in record_grad_steps)):
            score = get_score(
                batch=batch_hat, t=t_hat, score_model=score_model, sdes=sdes,
                sc_pos=sc_pos if use_self_conditioning else None
            )
        
        # Update sc_pos for next iteration (use current batch positions as conditioning)
        if use_self_conditioning:
            sc_pos = batch_hat.pos.detach()
        
        # # === DIAGNOSTIC: Log score stats ===
        # if i == 0 or i % log_every == 0 or i == N - 2:
        #     pos_score = score["pos"]
        #     # Flatten sigma for logging
        #     sigma_val = sigma_t[0, 0].item() if sigma_t.dim() > 1 else sigma_t[0].item()
        #     alpha_val = alpha_t[0, 0].item() if alpha_t.dim() > 1 else alpha_t[0].item()
            
        #     # Model output (before get_score divided by sigma) = score * sigma
        #     model_output_approx = pos_score * sigma_val  # This should be ≈ -ε, std ≈ 1.0
            
        #     logger.info(f"[DPM Step {i:3d}] t={t_hat[0].item():.4f}, α={alpha_val:.4f}, σ={sigma_val:.2f}")
        #     logger.info(f"  x_t: std={batch_hat.pos.std():.2f}, mean={batch_hat.pos.mean():.2f}")
        #     logger.info(f"  true_score (model/σ): std={pos_score.std():.6f}, mean={pos_score.mean():.6f}")
        #     logger.info(f"  model_output (≈-ε): std={model_output_approx.std():.4f}, mean={model_output_approx.mean():.4f}")
            
        #     # Check if score points toward origin (expected for centered data)
        #     # true_score = -ε/σ, where ε = (x_t - α*x_0)/σ
        #     # If x_0 ≈ 0 (centered), true_score ≈ -x_t/σ²
        #     expected_direction = -batch_hat.pos / (sigma_val ** 2)
        #     dot_product = (pos_score * expected_direction).sum()
        #     norms_product = pos_score.norm() * expected_direction.norm() + 1e-8
        #     direction_correlation = (dot_product / norms_product).item()
        #     logger.info(f"  score direction correlation (vs -x/σ²): {direction_correlation:.4f}")

        # t+dt < t_hat, lambad_t_next > lambda_t
        h_t = lambda_t_next - lambda_t

        # For a given noise schedule (cosine is what we use), compute the intermediate t_lambda
        lambda_t_middle = (lambda_t + lambda_t_next) / 2
        t_lambda = _t_from_lambda(sde=pos_sde, lambda_t=lambda_t_middle)

        # t_lambda has all the same components
        t_lambda = torch.full((batch.num_graphs,), t_lambda[0][0], device=device)

        alpha_t_lambda, sigma_t_lambda = pos_sde.mean_coeff_and_std(
            x=batch.pos, t=t_lambda, batch_idx=batch_idx
        )
        
        scale_term = alpha_t_lambda / alpha_t * batch_hat.pos
        score_term = sigma_t_lambda * sigma_t * (torch.exp(h_t / 2) - 1) * score["pos"]
        u = scale_term + score_term
        
        # === DIAGNOSTIC: Log update terms ===
        # if i == 0 or i % log_every == 0 or i == N - 2:
        #     logger.info(f"  scale_term std: {scale_term.std():.2f}, score_term std: {score_term.std():.4f}")
        #     logger.info(f"  u (intermediate): std={u.std():.2f}")

        # Update positions to the intermediate timestep t_lambda
        batch_u = batch.replace(pos=u)

        # Get node orientation at t_lambda

        # Denoise from t to t_lambda
        assert score["node_orientations"].shape == (u.shape[0], 3)
        assert batch.node_orientations.shape == (u.shape[0], 3, 3)
        so3_predictor = EulerMaruyamaPredictor(
            corruption=so3_sde, noise_weight=0.0, marginal_concentration_factor=1.0
        )
        drift, _ = so3_predictor.reverse_drift_and_diffusion(
            x=batch_hat.node_orientations,
            score=score["node_orientations"],
            t=t_hat,
            batch_idx=batch_idx,
        )
        sample, _ = so3_predictor.update_given_drift_and_diffusion(
            x=batch_hat.node_orientations,
            drift=drift,
            diffusion=0.0,
            dt=t_lambda[0] - t_hat[0],
        )  # dt is negative, diffusion is 0
        assert sample.shape == (u.shape[0], 3, 3)
        batch_u = batch_u.replace(node_orientations=sample)

        # Correction step
        # Evaluate score at updated pos and node orientations
        with torch.set_grad_enabled(grad_is_enabled and (i in record_grad_steps)):
            score_u = get_score(batch=batch_u, t=t_lambda, sdes=sdes, score_model=score_model)

        pos_next = (
            alpha_t_next / alpha_t * batch_hat.pos
            + sigma_t_next * sigma_t_lambda * (torch.exp(h_t) - 1) * score_u["pos"]
        )
        batch_next = batch.replace(pos=pos_next)

        assert score_u["node_orientations"].shape == (u.shape[0], 3)

        # Try a 2nd order correction
        dt_hat = t + dt - t_hat
        node_score = (
            score_u["node_orientations"]
            + 0.5
            * (score_u["node_orientations"] - score["node_orientations"])
            / (t_lambda[0] - t_hat[0])
            * dt_hat[0]
        )
        drift, diffusion = so3_predictor.reverse_drift_and_diffusion(
            x=batch_u.node_orientations,
            score=node_score,
            t=t_lambda,
            batch_idx=batch_idx,
        )
        sample, _ = so3_predictor.update_given_drift_and_diffusion(
            x=batch_hat.node_orientations,
            drift=drift,
            diffusion=0.0,
            dt=dt_hat[0],
        )  # dt is negative, diffusion is 0
        batch = batch_next.replace(node_orientations=sample)
        
    #     # === DIAGNOSTIC: Log pos_next stats ===
    #     if i == 0 or i % log_every == 0 or i == N - 2:
    #         logger.info(f"  pos_next: std={pos_next.std():.2f}, mean={pos_next.mean():.2f}")

    # # === DIAGNOSTIC: Final state ===
    # logger.info(f"[DPM Solver] Final pos: std={batch.pos.std():.2f}, range=[{batch.pos.min():.1f}, {batch.pos.max():.1f}]")
    # logger.info(f"[DPM Solver] Expected data std: ~10 Å (if centered)")

    return batch


def dpm_solver_preconditioned(
    sdes: dict[str, SDE],
    batch: Batch,
    N: int,
    score_model: torch.nn.Module,
    max_t: float,
    eps_t: float,
    device: torch.device,
    record_grad_steps: set[int] = set(),
    noise: float = 0.0,
    use_preconditioned: bool = True,
) -> ChemGraph:
    """DPM solver with optional preconditioned noise for Riemannian sampling.
    
    When the model predicts variance (L_local_params, C_global), uses
    preconditioned noise injection based on the learned covariance matrix.
    
    Position noise: L_local @ sqrt(C_global) @ z where z ~ N(0, I)
    Rotation noise: Standard isotropic (unchanged)
    
    If model doesn't predict variance, falls back to standard DPM solver.
    
    Args:
        sdes: Dictionary of SDEs for each field
        batch: Input batch (ChemGraph)
        N: Number of denoising steps
        score_model: Score model
        max_t: Maximum time
        eps_t: Minimum time (epsilon)
        device: Device to run on
        record_grad_steps: Steps to record gradients for
        noise: Noise injection parameter (for stochastic sampling)
        use_preconditioned: Whether to use preconditioned sampling (default True)
        
    Returns:
        Denoised ChemGraph
    """
    grad_is_enabled = torch.is_grad_enabled()
    assert isinstance(batch, ChemGraph)
    assert max_t < 1.0

    batch = batch.to(device)
    if isinstance(score_model, torch.nn.Module):
        score_model = score_model.to(device)
    pos_sde = sdes["pos"]
    assert isinstance(pos_sde, BaseVPSDE), f"pos SDE must be BaseVPSDE, got {type(pos_sde)}"

    batch = batch.replace(
        pos=sdes["pos"].prior_sampling(batch.pos.shape, device=device),
        node_orientations=sdes["node_orientations"].prior_sampling(
            batch.node_orientations.shape, device=device
        ),
    )
    batch = cast(ChemGraph, batch)

    so3_sde = sdes["node_orientations"]
    assert isinstance(so3_sde, SO3SDE)
    so3_sde.to(device)

    timesteps = torch.linspace(max_t, eps_t, N, device=device)
    dt = -torch.tensor((max_t - eps_t) / (N - 1)).to(device)
    ts_min = 0.0
    ts_max = 1.0
    
    # Standard noisers for rotation
    so3_noiser = EulerMaruyamaPredictor(
        corruption=so3_sde, noise_weight=1.0, marginal_concentration_factor=1.0
    )
    pos_noiser = EulerMaruyamaPredictor(
        corruption=pos_sde, noise_weight=1.0, marginal_concentration_factor=1.0
    )
    
    # Preconditioned predictor for positions
    precond_pos_predictor = PreconditionedEulerMaruyamaPredictor(
        corruption=pos_sde, noise_weight=1.0, marginal_concentration_factor=1.0
    )
    
    log_every = max(1, N // 10)
    for i in range(N - 1):
        t = torch.full((batch.num_graphs,), timesteps[i], device=device)
        t_hat = t - noise * dt if (i > 0 and t[0] > ts_min and t[0] < ts_max) else t

        # Apply noise (forward SDE step for stochastic sampling)
        # Rotation: standard isotropic
        node_orientations_hat = so3_noiser.forward_sde_step(
            x=batch.node_orientations, t=t, dt=(t_hat - t)[0], batch_idx=batch.batch
        )[0]
        # Position: standard for now (preconditioning happens in reverse step)
        pos_hat = pos_noiser.forward_sde_step(
            x=batch.pos, t=t, dt=(t_hat - t)[0], batch_idx=batch.batch
        )[0]
        
        batch_hat = batch.replace(pos=pos_hat, node_orientations=node_orientations_hat)

        batch_idx = batch_hat.batch
        alpha_t, sigma_t = pos_sde.mean_coeff_and_std(x=batch.pos, t=t_hat, batch_idx=batch_idx)
        lambda_t = torch.log(alpha_t / sigma_t)
        alpha_t_next, sigma_t_next = pos_sde.mean_coeff_and_std(
            x=batch.pos, t=t + dt, batch_idx=batch_idx
        )
        lambda_t_next = torch.log(alpha_t_next / sigma_t_next)

        h_t = lambda_t_next - lambda_t

        lambda_t_middle = (lambda_t + lambda_t_next) / 2
        t_lambda = _t_from_lambda(sde=pos_sde, lambda_t=lambda_t_middle)
        t_lambda = torch.full((batch.num_graphs,), t_lambda[0][0], device=device)

        alpha_t_lambda, sigma_t_lambda = pos_sde.mean_coeff_and_std(
            x=batch.pos, t=t_lambda, batch_idx=batch_idx
        )
        
        # Evaluate score (TRUE score; includes variance parameters if model supports it)
        with torch.set_grad_enabled(grad_is_enabled and (i in record_grad_steps)):
            score = get_score(batch=batch_hat, t=t_hat, score_model=score_model, sdes=sdes)
        has_variance = ("L_local_params" in score and 
                        "C_global" in score and 
                        "dense_mask" in score and 
                        use_preconditioned)

        # Position update: DPM-Solver-2 first step for TRUE SCORE
        # get_score returns true_score = model_output / sigma
        # NOTE: divide by 10.0 to compensate for nm -> Å sigma scaling
        u = (
            alpha_t_lambda / alpha_t * batch_hat.pos
            + sigma_t_lambda * sigma_t * (torch.exp(h_t / 2) - 1) * score["pos"]
        )
        batch_u = batch.replace(pos=u)

        # Rotation update to t_lambda
        so3_predictor = EulerMaruyamaPredictor(
            corruption=so3_sde, noise_weight=0.0, marginal_concentration_factor=1.0
        )
        drift, _ = so3_predictor.reverse_drift_and_diffusion(
            x=batch_hat.node_orientations,
            score=score["node_orientations"],
            t=t_hat,
            batch_idx=batch_idx,
        )
        sample, _ = so3_predictor.update_given_drift_and_diffusion(
            x=batch_hat.node_orientations,
            drift=drift,
            diffusion=0.0,
            dt=t_lambda[0] - t_hat[0],
        )
        batch_u = batch_u.replace(node_orientations=sample)

        # Correction step
        with torch.set_grad_enabled(grad_is_enabled and (i in record_grad_steps)):
            score_u = get_score(batch=batch_u, t=t_lambda, sdes=sdes, score_model=score_model)

        # Update variance info if available
        if has_variance:
            has_variance = ("L_local_params" in score_u and 
                           "C_global" in score_u and 
                           "dense_mask" in score_u)

        # Position correction for TRUE SCORE
        # NOTE: divide by 10.0 to compensate for nm -> Å sigma scaling
        pos_next = (
            alpha_t_next / alpha_t * batch_hat.pos
            + sigma_t_next * sigma_t_lambda * (torch.exp(h_t) - 1) * score_u["pos"]
        )
        
        # Inject preconditioned noise if available and noise > 0
        if has_variance and noise > 0 and i < N - 2:  # Don't add noise at final steps
            # Get preconditioned noise
            L_params = score_u["L_local_params"]  # [N, 6]
            C_global = score_u["C_global"]  # [B, L, L]
            dense_mask = score_u["dense_mask"]  # [B, L]
            
            # Add small preconditioned noise for stochastic sampling
            from torch_geometric.utils import to_dense_batch
            B = C_global.shape[0]
            L = C_global.shape[1]
            
            pos_next_dense, _ = to_dense_batch(pos_next, batch_idx)
            L_params_dense, _ = to_dense_batch(L_params, batch_idx)
            
            # Build covariance matrices
            L_local = build_cholesky_3x3_for_sampling(L_params_dense)
            C_global_reg = C_global + 0.01 * torch.eye(L, device=device, dtype=pos_next.dtype)
            try:
                U_global = torch.linalg.cholesky(C_global_reg)
            except RuntimeError:
                U_global = torch.eye(L, device=device, dtype=pos_next.dtype).unsqueeze(0).expand(B, -1, -1)
            
            # Generate preconditioned noise
            z = torch.randn(B, L, 3, device=device, dtype=pos_next.dtype)
            z_global = torch.bmm(U_global, z)
            z_precond = torch.matmul(L_local, z_global.unsqueeze(-1)).squeeze(-1)
            
            # Scale by noise level and add
            noise_scale = noise * sigma_t_next.mean() * 0.1  # Small noise injection
            pos_next_dense = pos_next_dense + noise_scale * z_precond
            
            # Convert back to sparse
            pos_next = pos_next_dense[dense_mask.bool()]
        
        batch_next = batch.replace(pos=pos_next)

        # Rotation 2nd order correction
        dt_hat = t + dt - t_hat
        node_score = (
            score_u["node_orientations"]
            + 0.5
            * (score_u["node_orientations"] - score["node_orientations"])
            / (t_lambda[0] - t_hat[0])
            * dt_hat[0]
        )
        drift, _ = so3_predictor.reverse_drift_and_diffusion(
            x=batch_u.node_orientations,
            score=node_score,
            t=t_lambda,
            batch_idx=batch_idx,
        )
        sample, _ = so3_predictor.update_given_drift_and_diffusion(
            x=batch_hat.node_orientations,
            drift=drift,
            diffusion=0.0,
            dt=dt_hat[0],
        )
        batch = batch_next.replace(node_orientations=sample)


    return batch
