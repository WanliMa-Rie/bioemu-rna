# Idea 2: Gaussian Distribution Score (高斯分布 Score)

## 概述

传统的 score-based diffusion 模型假设在给定含噪样本 $x_t$ 的条件下，score 的预测是一个**确定性**的点估计：

$$s_\theta(x_t) \approx \nabla_{x_t} \log p_t(x_t)$$

然而，对于 RNA 这样具有构象动态性（conformational dynamics）的生物大分子，同一个含噪样本 $x_t$ 可能对应**多个**干净结构 $x_0^{(1)}, x_0^{(2)}, \dots, x_0^{(K)}$（来自同一个 cluster）。这意味着真实的 score 本身存在分布。

**Gaussian Distribution Score** 允许模型预测 score 的**分布**而非点估计：

$$p_t(s | x_t) = \mathcal{N}(s | \mu_\theta(x_t), \Sigma_\theta(x_t))$$

其中：
- $\mu_\theta$：预测的 score 均值（现有模型已经预测）
- $\Sigma_\theta$：预测的 score 协方差（**本功能新增**）

## 物理意义

协方差矩阵 $\Sigma_\theta$ 捕捉了 RNA 构象动态性的信息：
- **大方差区域**：对应灵活的 loop、linker 区域
- **小方差区域**：对应刚性的 helix、stem 区域

通过学习这种不确定性，模型可以：
1. 更好地捕捉 RNA 的构象分布
2. 在采样时考虑不确定性
3. 为下游任务提供置信度信息

## 方法设计：方案二（Cholesky 分解）

### 协方差参数化

为了高效地参数化 $6N \times 6N$ 的协方差矩阵（$N$ 为残基数，6 为每个残基的自由度：3 平移 + 3 旋转），我们采用 **Cholesky 分解** 结合 **Kronecker 积**：

$$\Sigma = L_{local} (C_{global} \otimes I_6) L_{local}^T$$

其中：
- $L_{local} = \mathrm{blockdiag}(L_1, L_2, \dots, L_N)$：块对角矩阵，每个 $L_i$ 是 6×6 下三角矩阵（21 参数/残基）
- $C_{global}$：$N \times N$ 的全局相关性矩阵（从 pair representation 预测）
- $I_6$：6×6 单位矩阵

### 参数来源

```
┌─────────────────────────────────────────────────────────────────┐
│                        模型输出                                  │
├─────────────────────────────────────────────────────────────────┤
│  Encoder Output (x1d)                 Pair Representation (x2d) │
│         │                                      │                │
│         ▼                                      ▼                │
│  ┌──────────────┐                     ┌──────────────────────┐  │
│  │ fc_t (N×3)   │ → Position Score μ  │ fc_C_global          │  │
│  │ fc_eps (N×3) │ → Rotation Score μ  │ x2d → N×N 相关矩阵   │  │
│  │ fc_L_local   │ → Cholesky L_i (21) │        ↓             │  │
│  │ (N×21)       │                     │    Symmetrize        │  │
│  └──────────────┘                     │    Set diag=1        │  │
│                                       │        ↓             │  │
│                                       │    C_global          │  │
│                                       └──────────────────────┘  │
└─────────────────────────────────────────────────────────────────┘
```

## 损失函数

### 单结构模式 (K=1: Anchor Loss Only)

$$\mathcal{L} = \mathcal{L}_{Mahal} + \lambda(t) \cdot \mathcal{L}_{log-det}$$

- $\mathcal{L}_{Mahal} = \frac{1}{2}\|z\|^2$ (Mahalanobis 距离)
- $\mathcal{L}_{log-det} = \frac{1}{2}\log|\Sigma|$ (log 行列式正则化)

### 多结构模式 (K>1: Ensemble NLL)

$$\mathcal{L} = -\log\left[\frac{1}{K}\sum_{k=1}^K \exp\left(-\frac{1}{2}\|z_k\|^2\right)\right] + \lambda(t) \cdot \frac{1}{2}\log|\Sigma|$$

其中 $z_k$ 是第 $k$ 个目标的白化残差。

**Ensemble NLL 的物理意义**：
- 对 K 个目标的**似然**取平均（使用 logsumexp 保证数值稳定）
- 鼓励预测均值位于 K 个目标的"凸包"内
- 学习能够覆盖 K 个目标分布的方差

### 时间相关权重

$$\lambda(t) = \lambda_{ens} \cdot (1 - t)$$

物理意义：
- **低 t（干净数据）**：$\lambda(t) \approx \lambda_{ens}$，方差学习权重高
- **高 t（纯噪声）**：$\lambda(t) \approx 0$，专注于均值预测

## 代码实现

### 修改的文件

| 文件 | 修改内容 |
|------|----------|
| `src/bioemu/structure_module.py` | `DiffHead` 添加 `fc_L_local` 输出头 |
| `src/bioemu/models.py` | `DistributionalGraphormer` 添加 `fc_C_global` 输出头 |
| `src/bioemu/denoiser.py` | `get_score` 透传方差参数 |
| `src/bioemu/training/gaussian_loss.py` | **新增**：Ensemble NLL (logsumexp) + Cholesky 损失 |
| `src/bioemu/training/rna_cluster_dataset.py` | 添加 `ensemble_k`，返回 K 个结构 |
| `src/bioemu/training/train_diffusion.py` | `_collate_fn_ensemble` + 训练循环 |
| `config/training/config.yaml` | `training.var.enabled`, `ensemble_k` |
| `config/training/model_config.yaml` | `predict_var` 参数 |

### 数据流程

```
RNAClusterDataset (ensemble_k=5)
    │
    └─ __getitem__(idx) 返回 [cg_1, cg_2, ..., cg_K]
           │
           ▼
    _collate_fn_ensemble(batch)
           │
           └─ 返回 (anchor_batch, [batch_1, batch_2, ..., batch_K])
                  │
                  ▼
           训练循环
                  │
                  ├─ 对 anchor_batch 加噪得到 noisy_batch
                  │
                  ├─ 模型前向传播得到 μ, L_local, C_global
                  │
                  └─ 对 K 个 batch 分别计算 target score
                         │
                         ▼
                  gaussian_score_matching_loss
                         │
                         └─ 计算 Ensemble NLL (logsumexp over K)
```

## 使用方法

### 配置启用

**config/training/config.yaml:**
```yaml
training:
  var:
    enabled: true      # 启用方差预测
    lambda_ens: 1.0    # 基础 ensemble loss 权重
    ensemble_k: 5      # 每个样本从 cluster 采样的结构数
```

**config/training/model_config.yaml:**
```yaml
score_model:
  predict_var: true    # 模型预测方差
```

### 命令行参数

```bash
python -m bioemu.training.train_diffusion \
    --config config/training/config.yaml \
    --var-enabled \
    --var-lambda-ens 1.0 \
    --var-ensemble-k 5
```

## 监控指标

训练时会记录以下额外指标：
- `mahal_loss`：Mahalanobis 距离/Ensemble NLL 损失
- `log_det_loss`：Log 行列式损失
- `var_loss`：总方差相关损失
- `lambda_t_mean`：当前 batch 的平均时间相关权重
- `ensemble_k`：使用的 K 值（仅在多结构模式）

## 参考文献

- [Gaussian Distribution Score 设计文档](./gaussian_distribution_score.md)
- [BioEmu 论文](https://arxiv.org/abs/2306.05445)

