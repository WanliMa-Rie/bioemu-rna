# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.
#  Code taken from the MFMP-Protein/distributional graphormer codebase, with some modifications.

import math

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.utils import to_dense_adj, to_dense_batch

from .chemgraph import ChemGraph
from .so3_sde import rotvec_to_rotmat


class FeedForward(nn.Module):
    """Standard single hidden layer MLP with dropout and GELU activations."""

    def __init__(self, d_model: int, dim_feedforward: int, dropout: float):
        super().__init__()
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class DiffHead(nn.Module):
    """
    MLP network that takes the invariant sequence representation as input and outputs a
    denoised SE(3) estimate.

    Outputs
    -------
    - Translation update (local frame): used to construct x0_pos from x_t.
    - Rotation update (3x3 matrix): used to construct x0_rot from R_t.
    
    When predict_var=True, also outputs parameters for the local Cholesky factor L_i (6x6 lower
    triangular matrix = 21 parameters per residue) for Gaussian distribution score modeling.
    """

    def __init__(self, ninp: int, predict_var: bool = False):
        super().__init__()
        self.predict_var = predict_var
        
        # Denoised heads
        self.fc_t = nn.Sequential(
            nn.LayerNorm(ninp),
            nn.Linear(ninp, ninp),
            nn.ReLU(),
            nn.Linear(ninp, 3),
        )
        self.fc_str = nn.Sequential(
            nn.LayerNorm(ninp),
            nn.Linear(ninp, ninp),
            nn.ReLU(),
            nn.Linear(ninp, 9),  # 3x3 rotation update matrix (will be projected to SO(3)).
        )
        
        # Variance head (Riemannian: 3x3 local Cholesky factor for position only)
        if predict_var:
            # 3x3 lower triangular matrix has 3*(3+1)/2 = 6 parameters
            # This captures local anisotropic stiffness in R³ for each residue
            self.fc_L_local = nn.Sequential(
                nn.LayerNorm(ninp),
                nn.Linear(ninp, ninp),
                nn.ReLU(),
                nn.Linear(ninp, 6),
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        x0_pos = self.fc_t(x)
        x0_rot = self.fc_str(x)
        L_local_params = self.fc_L_local(x) if self.predict_var else None
        return (x0_pos, x0_rot, L_local_params)

class SAAttention(nn.Module):
    """DiG version of the invariant point attention module. See AF2 supplement Alg 22.
    I believe SA might stand for "Structural Attention", see App B.3 in the DiG paper.

    The forward pass of this module is identical to IPA as described in Alg 22 in AF2 supplement,
    with the following changes:
        1. An extra linear map is applied to the pair representation.
        2. Dropout is applied to the output. (In AF2 it is applied outside of IPA. This may be
            equivalent.)


    Args:
        d_model: Dimension of attention dot product * number of heads.
        d_pair: Dimension of the pair representation.
        n_head: Number of attention heads.
        dropout: Dropout probability.
    """

    def __init__(self, d_model: int, d_pair: int, n_head: int, dropout: float = 0.1):
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("The hidden size is not a multiple of the number of attention heads.")
        self.n_head = n_head
        self.d_k = d_model // n_head

        self.scalar_query = nn.Linear(d_model, d_model, bias=False)
        self.scalar_key = nn.Linear(d_model, d_model, bias=False)
        self.scalar_value = nn.Linear(d_model, d_model, bias=False)
        self.pair_bias = nn.Linear(d_pair, n_head, bias=False)
        self.point_query = nn.Linear(
            d_model, n_head * 3 * 4, bias=False
        )  # 4 is N_query_points in Alg 22.
        self.point_key = nn.Linear(
            d_model, n_head * 3 * 4, bias=False
        )  # 4 is N_query_points in Alg 22.
        self.point_value = nn.Linear(
            d_model, n_head * 3 * 8, bias=False
        )  # 8 is N_point_values in Alg 22.

        self.scalar_weight = 1.0 / math.sqrt(3 * self.d_k)  # Alg 22 line 7, w_L / sqrt(d_k).
        self.point_weight = 1.0 / math.sqrt(3 * 4 * 9 / 2)  # Alg 22 line 7, w_C * w_L.
        self.trained_point_weight = nn.Parameter(
            torch.rand(n_head)
        )  # gamma^h, AF2 Supp Section 1.8.2.
        self.pair_weight = 1.0 / math.sqrt(3)  # Alg 22 line 7, w_L.

        self.pair_value = nn.Linear(
            d_pair, d_model, bias=False
        )  # NOTE: AF2 IPA does not have this.

        self.fc_out = nn.Linear(d_model * 2 + n_head * 8 * 4, d_model, bias=True)  # Alg 22 line 11.
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x1d: torch.Tensor,
        x2d: torch.Tensor,
        pose: tuple[torch.Tensor, torch.Tensor],
        bias: torch.Tensor,
    ) -> torch.Tensor:

        """Forward pass of the SAAttention module.

        Args:
            x1d: Invariant sequence representation.
            x2d: Invariant pair representation.
            pose: Tuple of translation and inverse rotation vectors.
            bias: Pair bias, used to encode masking.
        """
        T, R = pose[0], pose[1].transpose(
            -1, -2
        )  # Transpose to go back to rotations from inverse rotations.

        # Compute scalar attention queries keys and values.
        # Alg 22 line 1, shape [B, L, nhead, C].
        q_scalar = self.scalar_query(x1d).reshape(*x1d.shape[:-1], self.n_head, -1)
        k_scalar = self.scalar_key(x1d).reshape(*x1d.shape[:-1], self.n_head, -1)
        v_scalar = self.scalar_value(x1d).reshape(*x1d.shape[:-1], self.n_head, -1)

        # Perform scalar dot product attention.
        # Alg 22 line 7, shape [B, nhead, L, L]
        scalar_attn = torch.einsum("bihc,bjhc->bhij", q_scalar * self.scalar_weight, k_scalar)

        # Compute point attention queries keys and values.
        # Alg 22 line 2-3, shape [B, L, nhead, num_points, 3]
        q_point_local = self.point_query(x1d).reshape(*x1d.shape[:-1], self.n_head, -1, 3)
        k_point_local = self.point_key(x1d).reshape(*x1d.shape[:-1], self.n_head, -1, 3)
        v_point_local = self.point_value(x1d).reshape(*x1d.shape[:-1], self.n_head, -1, 3)

        def apply_affine(point: torch.Tensor, T: torch.Tensor, R: torch.Tensor):
            """Apply affine transformation (T, R) to point x. Acts as x -> R @ x + T. This follows
            AF2 Supplement Section 1.1.

            Args:
                point: Point to transform.
                T: Translation vector.
                R: Rotation matrix.

            Returns:
                Transformed point.
            """
            return (
                torch.matmul(R[:, :, None, None], point.unsqueeze(-1)).squeeze(-1)
                + T[:, :, None, None]
            )

        # Apply the frames to the attention points.
        # Alg 22 lines 7 and 10, shape [B, L, nhead, num_points, 3]
        q_point_global = apply_affine(q_point_local, T, R)
        k_point_global = apply_affine(k_point_local, T, R)
        v_point_global = apply_affine(v_point_local, T, R)

        # Compute squared distances between transformed points.
        # Alg 22 line 7, shape [B, L, L, nhead, num]
        # Use squared distance to avoid NaN gradient of sqrt(0)
        point_diff = q_point_global.unsqueeze(2) - k_point_global.unsqueeze(1)
        point_attn = torch.sum(point_diff**2, dim=-1)
        point_weight = self.point_weight * F.softplus(
            self.trained_point_weight
        )  # w_L * w_C * gamma^h
        point_attn = (
            -0.5 * point_weight[:, None, None] * torch.sum(point_attn, dim=-1).permute(0, 3, 1, 2)
        )

        # Alg 22 line 4.
        pair_attn = self.pair_weight * self.pair_bias(x2d).permute(0, 3, 1, 2)

        # Compute attention logits, Alg 22 line 7.
        attn_logits = scalar_attn + point_attn + pair_attn + bias  # [B, nhead, L, L]

        # Compute attention weights.
        # Alg 22 line 7, shape [B, nhead, L, L]
        attn = torch.softmax(attn_logits, dim=-1)

        # Alg 22 line 9.
        out_scalar = torch.einsum("bhij,bjhc->bihc", attn, v_scalar)
        out_scalar = out_scalar.reshape(*out_scalar.shape[:2], -1)

        # Alg 22 line 10.
        with torch.amp.autocast("cuda", enabled=False):
            out_point_global = torch.einsum(
                "bhij,bjhcp->bihcp", attn.float(), v_point_global.float()
            )
        # Inverse affine transformation, as per Alg 22 line 10, and AF2 Supplement Section 1.1.
        out_point_local = torch.matmul(
            R.transpose(-1, -2)[:, :, None, None],
            (out_point_global - T[:, :, None, None]).unsqueeze(-1),
        ).squeeze(-1)

        # Alg 22 line 11.
        # NOTE: 使用 sqrt(sum(x^2) + eps) 确保梯度在 x=0 时有定义
        out_point_norm = torch.sqrt(torch.sum(out_point_local ** 2, dim=-1) + 1e-8)
        out_point_norm = out_point_norm.reshape(*out_point_norm.shape[:2], -1)
        out_point_local = out_point_local.reshape(*out_point_local.shape[:2], -1)

        # NOTE: AF2 IPA does not project x2d as in here, i.e., v_pair = x2d in AF2.
        v_pair = self.pair_value(x2d).reshape(*x2d.shape[:-1], self.n_head, -1)

        # Alg 22 line 8.
        out_pair = torch.einsum("bhij,bijhc->bihc", attn, v_pair)
        out_pair = out_pair.reshape(*out_pair.shape[:2], -1)

        # Alg 22 line 11.
        out_feat = torch.cat([out_scalar, out_point_local, out_pair, out_point_norm], dim=-1)

        # NOTE: AF2 includes dropout outside IPA, not inside. See AF2 Alg 22 line 6.
        x = self.dropout(self.fc_out(out_feat))
        return x  # [B, L, C]


class SAEncoderLayer(nn.Module):
    """IPA interleaved with layernorm and MLP."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        n_head: int,
        dim_feedforward: int,
        dropout: float,
        extra_residue_embeds: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SAAttention(d_model=d_model, d_pair=d_pair, n_head=n_head, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model=d_model, dim_feedforward=dim_feedforward, dropout=dropout)
        self.extra_residue_embeds = extra_residue_embeds
        if self.extra_residue_embeds:
            # Define embeddings for 1D and 2D features. 1D is for residue types, we assume the number of residue types is not more than 30.
            # 2D is for pairwise combinations of residue types, so we assume n_residue_types^2 combinations, use 1000 for safety.
            self.x1d_mul = nn.Embedding(30, d_model)
            self.x1d_add = nn.Embedding(30, d_model)
            self.x2d_mul = nn.Embedding(1000, d_pair)
            self.x2d_add = nn.Embedding(1000, d_pair)

            # alpha_1d and alpha_2d control the contribution of the extra residue embeddings.
            # When zero, the extra embeddings have no effect.
            self.alpha_1d = nn.Parameter(torch.tensor(0.0))
            self.alpha_2d = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        x1d: torch.Tensor,
        x2d: torch.Tensor,
        pose: tuple[torch.Tensor, torch.Tensor],
        bias: torch.Tensor,
        batch_index: torch.Tensor,
        edge_index: torch.Tensor,
        node_labels: torch.LongTensor | None = None,
    ) -> torch.Tensor:
        # Add additional residue embeddings if specified
        if self.extra_residue_embeds:
            assert node_labels is not None
            node_emb_mul_batch = self.x1d_mul(node_labels)
            node_emb_mul, _ = to_dense_batch(
                node_emb_mul_batch, batch_index
            )  # [B, L, 384], embedding of the node features.
            node_emb_add_batch = self.x1d_add(node_labels)
            node_emb_add, _ = to_dense_batch(node_emb_add_batch, batch_index)

            # Create edge_labels from pair-wise node labels
            assert edge_index is not None
            edge_labels = node_labels[edge_index[0]] * 30 + node_labels[edge_index[1]]

            edge_emb_mul_batch = self.x2d_mul(edge_labels)
            edge_emb_mul = to_dense_adj(  # [B, L, L, 128]
                edge_index, batch_index, edge_attr=edge_emb_mul_batch
            ).to(torch.float32)
            edge_emb_add_batch = self.x2d_add(edge_labels)
            edge_emb_add = to_dense_adj(edge_index, batch_index, edge_attr=edge_emb_add_batch).to(
                torch.float32
            )

            x1d = x1d + self.alpha_1d * (x1d * node_emb_mul + node_emb_add)
            x2d = x2d + self.alpha_2d * (x2d * edge_emb_mul + edge_emb_add)

        x1d = x1d + self.attn(self.norm1(x1d), x2d, pose, bias)
        x1d = x1d + self.ffn(self.norm2(x1d))
        return x1d


class SAEncoder(nn.Module):
    """Stack of IPA layers interleaved with layernorm and MLPs."""

    def __init__(self, n_layer: int, **kwargs):
        super().__init__()
        self.layers = nn.ModuleList([SAEncoderLayer(**kwargs) for _ in range(n_layer)])

    def forward(
        self,
        x1d: torch.Tensor,
        x2d: torch.Tensor,
        pose: tuple[torch.Tensor, torch.Tensor],
        bias: torch.Tensor,
        context: ChemGraph,
    ) -> torch.Tensor:
        batch_index = context.batch
        edge_index = context.edge_index
        node_labels = context.node_labels  # node_labels is used for extra residue embeddings.

        for module in self.layers:
            x1d = module(
                x1d,
                x2d,
                pose,
                bias,
                batch_index=batch_index,
                edge_index=edge_index,
                node_labels=node_labels,
            )
        return x1d


class StructureModule(nn.Module):
    """Network that predicts a denoised SE(3) estimate from input translations and rotations.
    
    When predict_var=True, also predicts local Cholesky parameters for Gaussian distribution score.
    """

    def __init__(self, d_model: int, predict_var: bool = False, **kwargs):
        super().__init__()
        self.predict_var = predict_var
        self.encoder = SAEncoder(d_model=d_model, **kwargs)
        self.diff_head = DiffHead(ninp=d_model, predict_var=predict_var)

    def forward(
        self,
        pose: tuple[torch.Tensor, torch.Tensor],
        x1d: torch.Tensor,
        x2d: torch.Tensor,
        bias: torch.Tensor,
        context: ChemGraph,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        x1d = self.encoder(x1d, x2d, pose, bias, context=context)
        x0_pos, x0_rot, L_local_params = self.diff_head(x1d)
        return x0_pos, x0_rot, L_local_params, x1d


# ==============================================================================
# SE3-Diffusion Style Iterative Structure Module
# ==============================================================================

class BackboneUpdate(nn.Module):
    """
    SE3-Diffusion style backbone update.
    Outputs a 6D vector for updating rigids: [rot_update (3), trans_update (3)]
    
    The rotation update is an axis-angle vector, and the translation update
    is applied in the local frame.
    """
    
    def __init__(self, c_s: int):
        super().__init__()
        self.linear = nn.Linear(c_s, 6)
        # Zero initialization for stable training start (following SE3-diffusion)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
    
    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """
        Args:
            s: [B, L, C] node embeddings
        Returns:
            [B, L, 6] update vector (first 3 for rotation axis-angle, last 3 for translation)
        """
        return self.linear(s)


class StructureModuleTransition(nn.Module):
    """Transition layer after IPA (following SE3-diffusion/AlphaFold2)."""
    
    def __init__(self, c: int):
        super().__init__()
        self.linear_1 = nn.Linear(c, c)
        self.linear_2 = nn.Linear(c, c)
        self.linear_3 = nn.Linear(c, c)
        self.relu = nn.ReLU()
        self.ln = nn.LayerNorm(c)
        
        # Final layer zero init
        nn.init.zeros_(self.linear_3.weight)
        nn.init.zeros_(self.linear_3.bias)
    
    def forward(self, s: torch.Tensor) -> torch.Tensor:
        s_initial = s
        s = self.linear_1(s)
        s = self.relu(s)
        s = self.linear_2(s)
        s = self.relu(s)
        s = self.linear_3(s)
        s = s + s_initial
        s = self.ln(s)
        return s


def compose_rigid_update(
    R_curr: torch.Tensor, 
    t_curr: torch.Tensor, 
    update: torch.Tensor, 
    mask: torch.Tensor = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Compose current rigids with an update vector.
    Following SE3-diffusion's compose_q_update_vec logic.
    
    Args:
        R_curr: [B, L, 3, 3] current rotation matrices (forward: local->global)
        t_curr: [B, L, 3] current translations
        update: [B, L, 6] update vector (rot_update, trans_update)
        mask: [B, L] optional mask for which residues to update (1=update, 0=keep)
    
    Returns:
        R_new: [B, L, 3, 3] updated rotations
        t_new: [B, L, 3] updated translations
    """
    rot_update = update[..., :3]  # [B, L, 3] axis-angle
    trans_update = update[..., 3:]  # [B, L, 3]
    
    # Convert axis-angle to rotation matrix
    R_delta = rotvec_to_rotmat(rot_update)  # [B, L, 3, 3]
    
    # Compose rotations: R_new = R_curr @ R_delta (right multiply)
    R_new = torch.matmul(R_curr, R_delta)
    
    # Update translation in global frame: t_new = t_curr + R_curr @ trans_update
    t_new = t_curr + torch.matmul(R_curr, trans_update.unsqueeze(-1)).squeeze(-1)
    
    if mask is not None:
        mask_r = mask[..., None, None]  # [B, L, 1, 1]
        mask_t = mask[..., None]  # [B, L, 1]
        R_new = mask_r * R_new + (1 - mask_r) * R_curr
        t_new = mask_t * t_new + (1 - mask_t) * t_curr
    
    return R_new, t_new


class TorsionAngles(nn.Module):
    """Torsion angle prediction head (following SE3-diffusion)."""
    
    def __init__(self, c: int, num_torsions: int, eps: float = 1e-8):
        super().__init__()
        self.c = c
        self.eps = eps
        self.num_torsions = num_torsions
        
        self.linear_1 = nn.Linear(c, c)
        self.linear_2 = nn.Linear(c, c)
        self.linear_final = nn.Linear(c, num_torsions * 2)
        self.relu = nn.ReLU()
        
        # Zero init final layer
        nn.init.zeros_(self.linear_final.weight)
        nn.init.zeros_(self.linear_final.bias)
    
    def forward(self, s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s_initial = s
        s = self.linear_1(s)
        s = self.relu(s)
        s = self.linear_2(s)
        s = s + s_initial
        
        unnormalized = self.linear_final(s)
        norm = torch.sqrt(torch.sum(unnormalized ** 2, dim=-1, keepdim=True) + self.eps)
        normalized = unnormalized / norm
        return unnormalized, normalized


class StructureModuleIterative(nn.Module):
    """
    SE3-Diffusion style structure module with iterative rigid updates.
    
    Key differences from the original StructureModule:
    1. Each IPA layer updates the current rigids (pose)
    2. Skip connections from initial embeddings
    3. Transition layers after each IPA block
    4. BackboneUpdate outputs 6D for rigid composition
    
    The model predicts denoised frames (R_0, t_0) by iteratively refining
    the noisy input frames. Scores are computed externally from the
    predicted clean frames.
    """

    def __init__(
        self, 
        d_model: int, 
        d_pair: int,
        n_layer: int,
        n_head: int,
        dim_feedforward: int,
        dropout: float,
        predict_var: bool = False,
        c_skip: int = None,  # Skip connection dimension (default: d_model // 4)
        extra_residue_embeds: bool = False,
        **kwargs
    ):
        super().__init__()
        self.n_layer = n_layer
        self.predict_var = predict_var
        
        if c_skip is None:
            c_skip = d_model // 4
        
        # Build trunk with per-layer components
        self.trunk = nn.ModuleDict()
        
        for b in range(n_layer):
            # IPA layer
            self.trunk[f'ipa_{b}'] = SAAttention(
                d_model=d_model,
                d_pair=d_pair,
                n_head=n_head,
                dropout=dropout,
            )
            self.trunk[f'ipa_ln_{b}'] = nn.LayerNorm(d_model)
            
            # Skip connection embedding
            self.trunk[f'skip_embed_{b}'] = nn.Linear(d_model, c_skip)
            nn.init.zeros_(self.trunk[f'skip_embed_{b}'].weight)
            nn.init.zeros_(self.trunk[f'skip_embed_{b}'].bias)
            
            # Transformer for sequence mixing (following SE3-diffusion)
            tfmr_in = d_model + c_skip
            tfmr_layer = nn.TransformerEncoderLayer(
                d_model=tfmr_in,
                nhead=n_head,
                dim_feedforward=tfmr_in,
                batch_first=True,
                dropout=0.0,
                norm_first=False,
            )
            self.trunk[f'seq_tfmr_{b}'] = nn.TransformerEncoder(tfmr_layer, num_layers=1)
            self.trunk[f'post_tfmr_{b}'] = nn.Linear(tfmr_in, d_model)
            nn.init.zeros_(self.trunk[f'post_tfmr_{b}'].weight)
            nn.init.zeros_(self.trunk[f'post_tfmr_{b}'].bias)
            
            # Transition layer
            self.trunk[f'transition_{b}'] = StructureModuleTransition(d_model)
            
            # Backbone update for rigid iteration
            self.trunk[f'bb_update_{b}'] = BackboneUpdate(d_model)
        
        # Torsion prediction (psi angle, following SE3-diffusion)
        self.torsion_pred = TorsionAngles(d_model, num_torsions=1)
        
        # Optional variance prediction
        if predict_var:
            self.L_local_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 6),
            )
    

    def forward(
        self,
        pose: tuple[torch.Tensor, torch.Tensor],  # (trans_t, rot_t)
        x1d: torch.Tensor,
        x2d: torch.Tensor,
        bias: torch.Tensor,
        context: ChemGraph,
        node_mask: torch.Tensor = None,
        diffuse_mask: torch.Tensor = None,
    ) -> dict:
        """
        Args:
            pose: (T, R) input noisy frames
                T: [B, L, 3] translations
                R: [B, L, 3, 3] rotations (DiG convention: inverse rotations)
            x1d: [B, L, C] node embeddings (includes time embedding)
            x2d: [B, L, L, C'] pair embeddings
            bias: [B, 1, 1, L] attention bias (masking)
            context: ChemGraph with batch info
            node_mask: [B, L] valid residue mask (1=valid, 0=padding)
            diffuse_mask: [B, L] which residues to diffuse (1=diffuse, 0=fixed)
        
        Returns:
            dict with:
                - x0_pos: [B, L, 3] predicted clean translation
                - x0_rot: [B, L, 3, 3] predicted clean rotation (DiG inverse convention)
                - node_embed: [B, L, C] final node embeddings
                - psi: [B, L, 2] torsion angle prediction
                - L_local_params: [B, L, 6] (if predict_var)
        """
        T_init, R_init = pose
        
        R_curr = R_init
        T_curr = T_init.clone()
        
        init_node_embed = x1d
        node_embed = x1d * (node_mask[..., None] if node_mask is not None else 1.0)
        
        for b in range(self.n_layer):
            curr_pose = (T_curr, R_curr.transpose(-1, -2))
            
            # IPA attention
            ipa_embed = self.trunk[f'ipa_{b}'](
                node_embed, x2d, curr_pose, bias
            )
            if node_mask is not None:
                ipa_embed = ipa_embed * node_mask[..., None]
            node_embed = self.trunk[f'ipa_ln_{b}'](node_embed + ipa_embed)
            
            # Skip connection + Transformer
            skip = self.trunk[f'skip_embed_{b}'](init_node_embed)
            seq_tfmr_in = torch.cat([node_embed, skip], dim=-1)
            
            # Create attention mask for transformer (True = ignore)
            attn_mask = None
            if node_mask is not None:
                attn_mask = ~node_mask.bool()  # [B, L]
            
            seq_tfmr_out = self.trunk[f'seq_tfmr_{b}'](
                seq_tfmr_in, src_key_padding_mask=attn_mask
            )
            node_embed = node_embed + self.trunk[f'post_tfmr_{b}'](seq_tfmr_out)
            
            # Transition
            node_embed = self.trunk[f'transition_{b}'](node_embed)
            if node_mask is not None:
                node_embed = node_embed * node_mask[..., None]
            
            # Backbone update - update rigids
            # Only update residues that should be diffused
            update_mask = diffuse_mask if diffuse_mask is not None else None
            masked_embed = node_embed
            if update_mask is not None:
                masked_embed = node_embed * update_mask[..., None]
            
            rigid_update = self.trunk[f'bb_update_{b}'](masked_embed)  # [B, L, 6]
            R_curr, T_curr = compose_rigid_update(R_curr, T_curr, rigid_update, mask=update_mask)
        
        # Convert back to DiG inverse rotation convention
        R_out = R_curr  # [B, L, 3, 3]
        
        # Torsion prediction
        _, psi = self.torsion_pred(node_embed)
        
        result = {
            'x0_pos': T_curr,        # [B, L, 3] predicted clean translation
            'x0_rot': R_out,         # [B, L, 3, 3] predicted clean rotation (inverse)
            'node_embed': node_embed, # [B, L, C]
            'psi': psi,              # [B, L, 2]
        }
        
        if self.predict_var:
            result['L_local_params'] = self.L_local_head(node_embed)
        
        return result
