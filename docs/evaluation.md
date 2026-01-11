# RNA 结构集合评估指标说明

本文档描述用于评估 RNA 结构集合预测质量的各项指标。所有指标均基于 **C4' 骨架原子位置** 计算。

## 指标概览

| 指标 | 范围 | 方向 | 无需对齐 | 说明 |
|------|------|------|----------|------|
| lDDT | [0, 1] | 越高越好 | ✓ | 局部结构质量 |
| dRMSD | [0, ∞) Å | 越低越好 | ✓ | 距离矩阵差异 |
| RMSD | [0, ∞) Å | 越低越好 | ✗ | 全局结构偏差 |
| RMSF 相关性 | [-1, 1] | 越高越好 | N/A | 柔性预测质量 |

---

## lDDT（局部距离差异测试）

### 定义

lDDT 衡量两个结构之间的局部距离保持程度，**无需进行结构对齐**。对于参考结构中距离小于 cutoff 的每对残基，检查该距离在预测结构中是否被保持在容差阈值内。

### 公式

$$
\text{lDDT} = \frac{1}{N} \sum_{i,j: d_{ij}^{ref} < \text{cutoff}} \frac{1}{4} \sum_{t \in \{0.5, 1, 2, 4\}} \mathbb{1}[|d_{ij}^{ref} - d_{ij}^{pred}| < t]
$$

其中：
- $d_{ij}^{ref}$ = 参考结构中残基 $i$ 和 $j$ 之间的距离
- $d_{ij}^{pred}$ = 预测结构中残基 $i$ 和 $j$ 之间的距离
- cutoff = 15 Å（默认值）
- $t$ = 距离容差阈值（0.5, 1, 2, 4 Å）

### 分数解读

| 分数 | 质量 |
|------|------|
| > 0.9 | 优秀 |
| 0.7-0.9 | 良好 |
| 0.5-0.7 | 一般 |
| < 0.5 | 较差 |

### 使用示例

```python
from bioemu.training.evaluation import compute_lddt_c4prime

score = compute_lddt_c4prime(ref_pos, pred_pos, mask=None, cutoff=15.0)
```

---

## dRMSD（距离 RMSD）

### 定义

dRMSD 比较两个结构的成对距离矩阵差异。由于直接比较距离矩阵，**无需进行结构对齐**，对全局旋转和平移具有鲁棒性。

### 公式

$$
\text{dRMSD} = \sqrt{\frac{1}{N(N-1)} \sum_{i \neq j} (d_{ij}^{ref} - d_{ij}^{pred})^2}
$$

其中：
- $d_{ij}$ = 残基 $i$ 和 $j$ 之间的距离
- $N$ = 有效残基数量

### 分数解读

- 越低越好（0 = 距离矩阵完全相同）
- 相似结构的典型值：1-5 Å
- 值 > 10 Å 表示结构差异显著

### 使用示例

```python
from bioemu.training.evaluation import compute_drmsd

score = compute_drmsd(ref_pos, pred_pos, mask=None)
```

---

## RMSD（均方根偏差）

### 定义

RMSD 衡量对齐后两个结构之间的平均偏差。我们使用 **Kabsch 算法** 寻找最优叠合。

### 公式

$$
\text{RMSD} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \|\mathbf{x}_i^{ref} - R \cdot \mathbf{x}_i^{pred} - \mathbf{t}\|^2}
$$

其中：
- $R$ = 最优旋转矩阵（Kabsch 算法求得）
- $\mathbf{t}$ = 最优平移向量
- $\mathbf{x}_i$ = 残基 $i$ 的位置

### Kabsch 算法步骤

1. 将两个结构中心化（减去质心）
2. 计算互相关矩阵 $H = P^T Q$
3. 奇异值分解：$H = U \Sigma V^T$
4. 最优旋转：$R = V U^T$
5. 如果 $\det(R) < 0$，处理反射情况

### 分数解读

| RMSD (Å) | 解读 |
|----------|------|
| < 1 | 几乎相同 |
| 1-2 | 非常相似 |
| 2-5 | 折叠相似 |
| > 5 | 结构不同 |

### 使用示例

```python
from bioemu.training.evaluation import compute_alignment_rmsd

score = compute_alignment_rmsd(ref_pos, pred_pos, mask=None)
```

---

## RMSF 相关性

### 定义

RMSF（均方根涨落）衡量每个残基在结构集合中的柔性程度。RMSF 相关性比较预测的柔性分布与真实值之间的 Pearson 相关系数。

### 公式

**每个残基的 RMSF：**
$$
\text{RMSF}_i = \sqrt{\frac{1}{N} \sum_{k=1}^{N} \|\mathbf{x}_i^{(k)} - \bar{\mathbf{x}}_i\|^2}
$$

**Pearson 相关系数：**
$$
\rho = \frac{\sum_i (r_i^{pred} - \bar{r}^{pred})(r_i^{gt} - \bar{r}^{gt})}{\sqrt{\sum_i (r_i^{pred} - \bar{r}^{pred})^2 \sum_i (r_i^{gt} - \bar{r}^{gt})^2}}
$$

其中：
- $\mathbf{x}_i^{(k)}$ = 结构 $k$ 中残基 $i$ 的位置
- $\bar{\mathbf{x}}_i$ = 残基 $i$ 在整个集合中的平均位置
- $r_i$ = 残基 $i$ 的 RMSF 值

### 分数解读

| 相关系数 | 解读 |
|----------|------|
| > 0.8 | 优秀的柔性预测 |
| 0.5-0.8 | 良好 |
| 0-0.5 | 弱相关 |
| < 0 | 反相关（较差） |

### 使用示例

```python
from bioemu.training.evaluation import compute_rmsf_correlation

# pred_positions: (N_samples, L, 3)
# gt_positions: (N_gt, L, 3)
corr = compute_rmsf_correlation(pred_positions, gt_positions, mask=None)
```

---

## 集合评估

对于结构集合预测，可以一次性计算所有指标：

```python
from bioemu.training.evaluation import evaluate_ensemble

metrics = evaluate_ensemble(
    sampled_positions,  # (N_samples, L, 3)
    gt_positions,       # (N_gt, L, 3)
    mask=None,
)

# 返回指标：
# - max_lddt: 最佳 lDDT 分数
# - mean_lddt: 平均 lDDT
# - min_drmsd: 最佳 dRMSD（最低）
# - mean_drmsd: 平均 dRMSD
# - min_rmsd: 最佳 RMSD（最低）
# - mean_rmsd: 平均 RMSD
# - rmsf_correlation: 柔性相关性
# - diversity_rmsd: 样本成对 RMSD（集合多样性）
```

---

## 参考文献

1. **lDDT**: Mariani et al. (2013). "lDDT: a local superposition-free score for comparing protein structures and models using distance difference tests." *Bioinformatics*.

2. **Kabsch 算法**: Kabsch, W. (1976). "A solution for the best rotation to relate two sets of vectors." *Acta Crystallographica*.

3. **AlphaFlow**: Jing et al. (2023). "AlphaFold Meets Flow Matching for Generating Protein Ensembles."
