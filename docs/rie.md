# Riemannian Score-Based Generative Modeling for RNA Ensembles

解耦黎曼分数匹配 (Decoupled Riemannian Score Matching)

---

## 1. 核心动机

传统 RNA 扩散模型假设去噪分布是**各向同性的 (Isotropic)**，即所有残基在所有方向上刚度一致且相互独立。这违背了 RNA 物理特性：

| 问题 | 物理现象 |
|------|---------|
| **各向异性** | Stem 区刚性强，Loop 区柔性大；运动受骨架几何限制 |
| **长程协同** | 碱基配对导致远距残基必须同步运动 |

**解决方案**：预测结构化协方差矩阵 $\Sigma$，在统计上捕捉不确定性，在物理上近似自由能 Hessian。

---

## 2. 理论框架

### 2.1 解耦策略 (Decoupled Strategy)

| 组件 | 几何类型 | 处理方式 |
|------|---------|---------|
| **Orientation (SO(3))** | 欧氏 | 标准 Score Matching，各向同性 |
| **Position (R³)** | 黎曼 | Kronecker 分解协方差，各向异性 |

### 2.2 协方差建模 (Kronecker Factorization)

$$\Sigma_{\text{pos}} = (C_{\text{global}} \otimes I_3) \cdot L_{\text{block}} \cdot L_{\text{block}}^T \cdot (C_{\text{global}} \otimes I_3)^T$$

- $L_{\text{local}} \in \mathbb{R}^{N \times 3 \times 3}$: 块对角矩阵，捕捉**局部各向异性**
- $C_{\text{global}} \in \mathbb{R}^{N \times N}$: 相关性矩阵，捕捉**全局协同**

---

## 3. 网络架构

```
Input: x1d [B, L, 384], x2d [B, L, L, 128]
                    │
                    ▼
            ┌───────────────────┐
            │  Transformer/IPA  │
            └───────────────────┘
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
┌───────────────┐       ┌───────────────┐
│  Mean Heads   │       │ Variance Heads│
├───────────────┤       ├───────────────┤
│ Position [3]  │       │ L_local [6]   │ ← 3×3 Cholesky (6 params)
│ Rotation [3]  │       │ C_global [L,L]│ ← from x2d
└───────────────┘       └───────────────┘
```

### 关键文件

| 文件 | 功能 |
|------|------|
| `structure_module.py` | `DiffHead` 输出 6-dim `L_local_params` |
| `models.py` | `fc_C_global` 从 pair 特征预测相关性 |

---

## 4. 损失函数

### 4.1 Position Loss (黎曼 NLL)

**Whitening 过程**:
```
δ = pred_pos - target_pos    # 残差
y = L_local⁻¹ @ δ            # 局部解耦
z = U_global⁻¹ @ y           # 全局解耦 (U = chol(C_global))
```

**损失计算**:

| 模式 | 公式 |
|------|------|
| Anchor only (K=1) | $0.5 \|\|z\|\|^2 + 0.5 \lambda_t \log\|\Sigma\|$ |
| Ensemble (K>1) | $-\log\left[\frac{1}{K}\sum_k \exp(-0.5\|\|z_k\|\|^2)\right] + 0.5 \lambda_t \log\|\Sigma\|$ |

### 4.2 Rotation Loss (标准 MSE)

$$L_{\text{rot}} = \|s_{\text{pred}} - s_{\text{target}}\|^2$$

### 4.3 Total Loss

$$L = L_{\text{pos}} + \text{rotation\_weight} \times L_{\text{rot}}$$

### 关键文件

| 文件 | 功能 |
|------|------|
| `gaussian_loss.py` | `riemannian_score_matching_loss()` |
| `train_diffusion.py` | `_gaussian_score_matching_loss()` 调用 |

---

## 5. 采样器 (Preconditioned Langevin)

### 5.1 标准 vs 预条件采样

| 类型 | 位置噪声 |
|------|---------|
| Standard | $z \sim \mathcal{N}(0, I)$ |
| Preconditioned | $z_{\text{precond}} = L_{\text{local}} \cdot (\sqrt{C_{\text{global}}} \cdot z)$ |

### 5.2 物理效果

- **Stem 区**: 噪声极小，沿螺旋方向
- **配对残基**: 高度相关噪声，"共进退"

### 关键文件

| 文件 | 功能 |
|------|------|
| `denoiser.py` | `PreconditionedEulerMaruyamaPredictor`, `dpm_solver_preconditioned()` |

---

## 6. 训练配置

```yaml
# config/training/config.yaml

training:
  var:
    enabled: true           # 启用 Riemannian 模式
    lambda_ens: 1.0         # Log-det 正则化权重
    ensemble_k: 5           # 每样本采样 K 个 GT 结构
```

```yaml
# config/training/model_config.yaml

score_model:
  _target_: bioemu.models.DiGConditionalScoreModel
  predict_var: true         # 必须为 true
```

---

## 7. 运行训练

```bash
conda activate rna
cd /home/u5cs/wanli.u5cs/bioemu

# 单卡训练
python -m bioemu.training.train_diffusion \
    --config config/training/config.yaml

# SLURM 提交
sbatch scripts/train.slurm
```

---

## 8. 预期效果

| 层面 | 效果 |
|------|------|
| **几何** | 实现 R³ 上的黎曼流形学习，度量张量自动适应局部构象 |
| **物理** | $\Sigma^{-1}$ 充当 Hessian，隐式学习 RNA 力场参数 |
| **数据** | 利用 Pair Representation 预测全局耦合，解决"断链"和"结构松散"问题 |
| **效率** | $O(N^3)$ 复杂度（vs $O(N^2 \times 36)$ 原方案） |

---

## 9. 文件结构

```
bioemu/
├── src/bioemu/
│   ├── structure_module.py   # DiffHead (L_local 6-dim)
│   ├── models.py             # DistributionalGraphormer (C_global)
│   ├── denoiser.py           # Preconditioned sampler
│   └── training/
│       ├── gaussian_loss.py  # riemannian_score_matching_loss
│       └── train_diffusion.py# Training loop
├── config/training/
│   ├── config.yaml           # var.enabled: true
│   └── model_config.yaml     # predict_var: true
└── docs/
    └── rie.md                # 本文档
```
