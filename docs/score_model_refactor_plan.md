# BioEmu Score Model 重构方案：迭代更新 Rigids

## 目标

将 BioEmu 的 score model 改造为 SE3-Diffusion 的 IpaScore 风格：
1. **每个 Block 迭代更新 Rigids** (`curr_rigids`)
2. **最终从预测的去噪刚体 $(R_0, t_0)$ 解析计算 score**
3. **保持输出接口兼容** (`x0_pos`, `x0_rot`, `rot_score`, `trans_score`)

## 架构对比

### 当前 BioEmu 架构
```
Input: x_t, R_t, t
    ↓
x1d = Embedder(seq_features, t)
x2d = PairEmbed(pair_features)
    ↓
for layer in SAEncoder:
    x1d = SAEncoderLayer(x1d, x2d, pose=(x_t, R_t))  # pose 不变
    ↓
x0_pos, x0_rot = DiffHead(x1d)  # 单次预测
    ↓
Output: {x0_pos, x0_rot}
```

### 目标 SE3-Diffusion 架构
```
Input: x_t, R_t, t
    ↓
init_node_embed = Embedder(seq_features, t)
edge_embed = PairEmbed(pair_features)
curr_rigids = scale_rigids(init_rigids_from_input)
    ↓
for b in range(num_blocks):
    # IPA with current rigids
    ipa_embed = IPA(node_embed, edge_embed, curr_rigids)
    node_embed = LayerNorm(node_embed + ipa_embed)
    
    # Skip connection to initial embedding
    node_embed = TransformerEncoder(concat(node_embed, skip_embed(init_node_embed)))
    node_embed = Transition(node_embed)
    
    # UPDATE RIGIDS ← 关键差异
    rigid_update = BackboneUpdate(node_embed)  # 输出 6D
    curr_rigids = curr_rigids.compose(rigid_update)
    
    # Update edge representation
    edge_embed = EdgeTransition(node_embed, edge_embed)
    ↓
# 从最终预测的 rigids 计算 score
rot_score = calc_rot_score(init_rigids.rot, curr_rigids.rot, t)
trans_score = calc_trans_score(init_rigids.trans, curr_rigids.trans, t)
    ↓
Output: {rot_score, trans_score, final_rigids, psi}
```

## 改动方案

### 文件 1: `src/bioemu/structure_module.py`

#### 1.1 添加 BackboneUpdate 类（SE3-Diffusion 风格）

```python
class BackboneUpdate(nn.Module):
    """
    SE3-Diffusion style backbone update.
    Outputs a 6D vector for updating rigids: [rot_update (3), trans_update (3)]
    """
    def __init__(self, c_s: int):
        super().__init__()
        self.linear = nn.Linear(c_s, 6)
        # Zero initialization for stable training start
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
```

#### 1.2 添加 rigid 操作辅助函数

```python
def compose_rigid_update(R_curr: torch.Tensor, t_curr: torch.Tensor, 
                          update: torch.Tensor, mask: torch.Tensor = None):
    """
    Compose current rigids with an update vector.
    
    Args:
        R_curr: [B, L, 3, 3] current rotation matrices
        t_curr: [B, L, 3] current translations
        update: [B, L, 6] update vector (rot_update, trans_update)
        mask: [B, L] optional mask for which residues to update
    
    Returns:
        R_new: [B, L, 3, 3] updated rotations
        t_new: [B, L, 3] updated translations
    """
    rot_update = update[..., :3]  # [B, L, 3] axis-angle
    trans_update = update[..., 3:]  # [B, L, 3]
    
    # Convert axis-angle to rotation matrix
    from so3_sde import rotvec_to_rotmat
    R_delta = rotvec_to_rotmat(rot_update)  # [B, L, 3, 3]
    
    # Compose rotations: R_new = R_curr @ R_delta
    R_new = torch.matmul(R_curr, R_delta)
    
    # Update translation: t_new = t_curr + R_curr @ trans_update
    t_new = t_curr + torch.matmul(R_curr, trans_update.unsqueeze(-1)).squeeze(-1)
    
    if mask is not None:
        mask = mask[..., None]  # [B, L, 1]
        R_new = mask[..., None] * R_new + (1 - mask[..., None]) * R_curr
        t_new = mask * t_new + (1 - mask) * t_curr
    
    return R_new, t_new
```

#### 1.3 修改 SAEncoderLayer，添加 BackboneUpdate

```python
class SAEncoderLayerWithRigidUpdate(nn.Module):
    """IPA layer with per-layer rigid update (SE3-Diffusion style)."""

    def __init__(
        self,
        d_model: int,
        d_pair: int,
        n_head: int,
        dim_feedforward: int,
        dropout: float,
        extra_residue_embeds: bool = False,
        update_rigids: bool = True,  # NEW: whether to update rigids
    ):
        super().__init__()
        self.update_rigids = update_rigids
        
        # Original components
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = SAAttention(d_model=d_model, d_pair=d_pair, n_head=n_head, dropout=dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model=d_model, dim_feedforward=dim_feedforward, dropout=dropout)
        
        # NEW: Backbone update for rigid iteration
        if update_rigids:
            self.bb_update = BackboneUpdate(d_model)
        
        # Skip connection (SE3-Diffusion style)
        self.skip_embed = nn.Linear(d_model, d_model // 4)
        self.post_skip = nn.Linear(d_model + d_model // 4, d_model)
        
        # ... existing extra_residue_embeds code ...

    def forward(
        self,
        x1d: torch.Tensor,
        x2d: torch.Tensor,
        pose: tuple[torch.Tensor, torch.Tensor],
        bias: torch.Tensor,
        init_x1d: torch.Tensor = None,  # NEW: for skip connection
        diffuse_mask: torch.Tensor = None,  # NEW: mask for rigid updates
        **kwargs,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Returns:
            x1d: updated node embeddings
            pose: updated (trans, rot) if update_rigids else unchanged
        """
        T, R = pose
        
        # IPA + residual
        x1d = x1d + self.attn(self.norm1(x1d), x2d, pose, bias)
        
        # Skip connection from initial embeddings (SE3-Diffusion style)
        if init_x1d is not None:
            skip = self.skip_embed(init_x1d)
            x1d = self.post_skip(torch.cat([x1d, skip], dim=-1))
        
        # FFN + residual
        x1d = x1d + self.ffn(self.norm2(x1d))
        
        # UPDATE RIGIDS (the key SE3-Diffusion feature)
        if self.update_rigids:
            update = self.bb_update(x1d)  # [B, L, 6]
            R, T = compose_rigid_update(R, T, update, mask=diffuse_mask)
            pose = (T, R)
        
        return x1d, pose
```

#### 1.4 修改 StructureModule

```python
class StructureModuleIterative(nn.Module):
    """
    SE3-Diffusion style structure module with iterative rigid updates.
    
    每个 layer 都会更新 rigids，最终返回预测的去噪刚体。
    Score 从外部通过 diffuser 计算。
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
        coordinate_scaling: float = 0.1,  # SE3-diffusion uses this
        **kwargs
    ):
        super().__init__()
        self.n_layer = n_layer
        self.coordinate_scaling = coordinate_scaling
        
        # Per-block components
        self.layers = nn.ModuleList([
            SAEncoderLayerWithRigidUpdate(
                d_model=d_model,
                d_pair=d_pair,
                n_head=n_head,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                update_rigids=True,
                **kwargs
            )
            for _ in range(n_layer)
        ])
        
        # Edge transitions (except last layer, following SE3-diffusion)
        self.edge_transitions = nn.ModuleList([
            EdgeTransition(
                node_embed_size=d_model,
                edge_embed_in=d_pair,
                edge_embed_out=d_pair,
            )
            for _ in range(n_layer - 1)
        ])
        
        # Torsion prediction from final node embeddings
        self.torsion_pred = TorsionAngles(d_model, num_torsions=1)
        
        # Optional variance prediction
        self.predict_var = predict_var
        if predict_var:
            self.L_local_head = nn.Sequential(
                nn.LayerNorm(d_model),
                nn.Linear(d_model, d_model),
                nn.ReLU(),
                nn.Linear(d_model, 6),
            )
    
    def scale_trans(self, t):
        return t * self.coordinate_scaling
    
    def unscale_trans(self, t):
        return t / self.coordinate_scaling

    def forward(
        self,
        pose: tuple[torch.Tensor, torch.Tensor],  # (trans_t, rot_t)
        x1d: torch.Tensor,
        x2d: torch.Tensor,
        bias: torch.Tensor,
        context,
        node_mask: torch.Tensor = None,
        diffuse_mask: torch.Tensor = None,
    ) -> dict:
        """
        Args:
            pose: (T, R) input noisy frames
                T: [B, L, 3] translations
                R: [B, L, 3, 3] rotations (inverse, as per DiG convention)
            x1d: [B, L, C] node embeddings (includes time embedding)
            x2d: [B, L, L, C'] pair embeddings
            bias: [B, 1, 1, L] attention bias (masking)
            node_mask: [B, L] valid residue mask
            diffuse_mask: [B, L] which residues to diffuse (1=diffuse, 0=fixed)
        
        Returns:
            dict with:
                - final_trans: [B, L, 3] predicted clean translation
                - final_rot: [B, L, 3, 3] predicted clean rotation
                - node_embed: [B, L, C] final node embeddings
                - psi: [B, L, 2] torsion angle prediction
                - L_local_params: [B, L, 6] (if predict_var)
        """
        T_init, R_init = pose
        
        # Scale translations for stability (SE3-diffusion trick)
        T_curr = self.scale_trans(T_init.clone())
        R_curr = R_init.clone()
        
        init_x1d = x1d  # Save for skip connections
        edge_embed = x2d
        
        # Convert R from inverse to forward rotation (DiG uses inverse)
        R_curr = R_curr.transpose(-1, -2)
        
        for b in range(self.n_layer):
            x1d, (T_curr, R_curr) = self.layers[b](
                x1d=x1d,
                x2d=edge_embed,
                pose=(T_curr, R_curr),
                bias=bias,
                init_x1d=init_x1d,
                diffuse_mask=diffuse_mask,
                batch_index=context.batch,
                edge_index=context.edge_index,
                node_labels=context.node_labels,
            )
            
            # Mask node embeddings
            if node_mask is not None:
                x1d = x1d * node_mask[..., None]
            
            # Edge transition (except last layer)
            if b < self.n_layer - 1:
                edge_embed = self.edge_transitions[b](x1d, edge_embed)
                if node_mask is not None:
                    edge_mask = node_mask[..., None] * node_mask[..., None, :]
                    edge_embed = edge_embed * edge_mask[..., None]
        
        # Unscale translations
        T_curr = self.unscale_trans(T_curr)
        
        # Convert R back to inverse rotation (for consistency with DiG)
        R_curr = R_curr.transpose(-1, -2)
        
        # Torsion prediction
        _, psi = self.torsion_pred(x1d)
        
        result = {
            'final_trans': T_curr,       # [B, L, 3] predicted x0
            'final_rot': R_curr,         # [B, L, 3, 3] predicted R0 (inverse)
            'node_embed': x1d,           # [B, L, C]
            'psi': psi,                  # [B, L, 2]
        }
        
        if self.predict_var:
            result['L_local_params'] = self.L_local_head(x1d)
        
        return result
```

---

### 文件 2: `src/bioemu/models.py`

修改 `DistributionalGraphormer.forward()` 以使用新的 `StructureModuleIterative`：

```python
def forward(self, ...):
    # ... existing embedding code ...
    
    # Run iterative structure module
    struct_output = self.st_module(
        pose=(T_perturbed, IR_perturbed),
        x1d=x1d,
        x2d=x2d,
        bias=bias,
        context=context,
        node_mask=~attn_mask,
        diffuse_mask=1 - fixed_mask,  # diffuse non-fixed residues
    )
    
    # Extract predictions
    T_out = struct_output['final_trans']  # [B, L, 3]
    R_out = struct_output['final_rot']    # [B, L, 3, 3]
    
    # Return back to sparse graph representation
    T_out = T_out[mask]  # [N, 3]
    R_out = R_out[mask]  # [N, 3, 3]
    
    result = {
        "x0_pos": T_out,               # for training compatibility
        "x0_rot": R_out,               # for training compatibility
        "final_rigids": struct_output, # full struct output
    }
    
    # ... torsion, variance outputs ...
    
    return result
```

---

### 文件 3: `src/bioemu/training/train_diffusion.py`

训练代码基本不变，因为模型仍然输出 `x0_pos` 和 `x0_rot`，score 从外部计算：

```python
# 模型输出预测的 x0
pred_x0_pos = model_output["x0_pos"]  # [N, 3]
pred_x0_rot = model_output["x0_rot"]  # [N, 3, 3]

# 外部计算 score（已有代码）
pred_rot_vf = rot_vf(pred_x0_rot, noisy_batch.node_orientations)
pred_rot_score = sdes["node_orientations"].compute_score(pred_rot_vf, t)
pred_trans_score = -(noisy_pos - alpha_t * pred_x0_pos) / (sigma_t + eps)
```

---

## 实现步骤

1. **添加 `BackboneUpdate` 类** 到 `structure_module.py`
2. **添加 `compose_rigid_update` 辅助函数**
3. **创建 `SAEncoderLayerWithRigidUpdate`**（扩展现有 `SAEncoderLayer`）
4. **创建 `StructureModuleIterative`**（替换或扩展现有 `StructureModule`）
5. **更新 `DistributionalGraphormer`** 使用新模块
6. **添加配置开关** 让用户选择原版或迭代版本

---

## 可选增强

### 添加 `EdgeTransition`（SE3-Diffusion 风格）

```python
class EdgeTransition(nn.Module):
    """Update edge embeddings using updated node embeddings."""
    
    def __init__(self, node_embed_size: int, edge_embed_in: int, edge_embed_out: int):
        super().__init__()
        self.node_proj = nn.Linear(node_embed_size, node_embed_size // 2)
        hidden = node_embed_size + edge_embed_in
        self.trunk = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.out_proj = nn.Linear(hidden, edge_embed_out)
        self.layer_norm = nn.LayerNorm(edge_embed_out)
    
    def forward(self, node_embed, edge_embed):
        # node_embed: [B, L, C], edge_embed: [B, L, L, C']
        node_proj = self.node_proj(node_embed)  # [B, L, C//2]
        B, L, _ = node_proj.shape
        
        # Outer product: [B, L, L, C]
        edge_bias = torch.cat([
            node_proj[:, :, None, :].expand(-1, -1, L, -1),
            node_proj[:, None, :, :].expand(-1, L, -1, -1),
        ], dim=-1)
        
        edge_embed = torch.cat([edge_embed, edge_bias], dim=-1)
        edge_embed = self.out_proj(self.trunk(edge_embed) + edge_embed[..., :self.trunk[0].in_features])
        return self.layer_norm(edge_embed)
```

---

## 总结

| 改动 | 复杂度 | 收益 |
|------|--------|------|
| 添加 BackboneUpdate | 低 | 实现迭代更新基础 |
| 修改 SAEncoderLayer | 中 | 每层更新 rigids |
| 创建 StructureModuleIterative | 中 | 完整 SE3-Diffusion 风格 |
| 添加 EdgeTransition | 低 | 更好的边特征更新 |
| 修改 models.py 接口 | 低 | 接口兼容 |

这个方案保持了与现有训练代码的兼容性，同时引入了 SE3-Diffusion 的核心设计思想。
