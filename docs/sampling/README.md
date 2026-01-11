# Sampling Documentation

本目录包含BioEmu采样算法的详细技术文档。

## 文档列表

### 1. [DPM-Solver-2 算法](./dpm_solver.md)
**核心采样算法**，包含：
- 数学原理（VP-SDE、对数信噪比变换）
- 完整算法流程和伪代码
- 核心公式推导
- 实现细节和代码示例
- 参数选择指南
- 与Euler-Maruyama的对比

**适用读者**: 所有用户

---

### 2. [Preconditioned Sampling](./preconditioned_sampling.md)
**高级功能**：使用学习到的协方差矩阵进行自适应采样，包含：
- Gaussian Distribution Score框架
- 协方差矩阵的Kronecker分解
- 预条件噪声生成算法
- 标准vs预条件采样的对比
- 性能优化技巧

**适用读者**: 使用Gaussian模式的用户

---

## 快速导航

### 我应该读哪个文档？

**如果你想...**

- ✅ **理解采样是如何工作的** → 阅读 [DPM-Solver](./dpm_solver.md)
- ✅ **调整采样参数**（步数、噪声） → 阅读 [DPM-Solver § 参数说明](./dpm_solver.md#参数说明)
- ✅ **启用方差预测的采样** → 阅读 [Preconditioned Sampling](./preconditioned_sampling.md)
- ✅ **对比确定性vs随机采样** → 阅读 [DPM-Solver § 参数选择](./dpm_solver.md#参数选择指南)
- ✅ **优化采样速度** → 阅读 [Preconditioned Sampling § 性能优化](./preconditioned_sampling.md#性能优化)

---

## 关键概念速查

| 概念 | 说明 | 文档位置 |
|------|------|---------|
| **DPM-Solver-2** | 二阶ODE求解器，核心采样算法 | [dpm_solver.md](./dpm_solver.md) |
| **对数信噪比 λ** | 简化SDE的变换空间 | [dpm_solver.md § 数学基础](./dpm_solver.md#数学基础) |
| **二阶修正** | 使用两次score评估提高精度 | [dpm_solver.md § 核心公式](./dpm_solver.md#核心公式) |
| **noise参数** | 控制随机性：0=ODE, >0=SDE | [dpm_solver.md § 参数说明](./dpm_solver.md#噪声参数-noise) |
| **预条件噪声** | 自适应各向异性随机性 | [preconditioned_sampling.md](./preconditioned_sampling.md) |
| **Kronecker分解** | 高效协方差矩阵表示 | [preconditioned_sampling.md § 数学原理](./preconditioned_sampling.md#数学原理) |

---

## 常用代码片段

### 标准采样（确定性）

```python
from bioemu.denoiser import dpm_solver

sampled_batch = dpm_solver(
    sdes=sdes,
    batch=context_batch,
    N=100,              # 100步
    score_model=score_model,
    max_t=0.999,
    eps_t=0.001,
    device=device,
    noise=0.0,          # ODE模式（确定性）
)
```

### 随机ensemble采样

```python
from bioemu.denoiser import dpm_solver

sampled_batch = dpm_solver(
    sdes=sdes,
    batch=context_batch,
    N=100,
    score_model=score_model,
    max_t=0.999,
    eps_t=0.001,
    device=device,
    noise=0.5,          # SDE模式（随机性）
)
```

### Preconditioned采样（需要方差预测）

```python
from bioemu.denoiser import dpm_solver_preconditioned

sampled_batch = dpm_solver_preconditioned(
    sdes=sdes,
    batch=context_batch,
    N=100,
    score_model=score_model,
    max_t=0.999,
    eps_t=0.001,
    device=device,
    noise=0.5,
    use_preconditioned=True,  # 启用预条件
)
```

---

## 参数推荐

| 场景 | N | noise | use_preconditioned |
|------|---|-------|--------------------|
| 快速验证 | 20 | 0.0 | False |
| 单结构预测 | 100 | 0.0 | False |
| Ensemble (K=10) | 100 | 0.3-0.5 | True |
| Ensemble (K=50) | 100 | 0.5-0.7 | True |
| 高质量展示 | 200 | 0.0 | False |

---

## 性能基准

**硬件**: V100 GPU, RNA长度=100残基

| 配置 | 时间/样本 | 质量(RMSD) |
|------|----------|-----------|
| N=50, noise=0.0 | 2.5秒 | 3.2 Å |
| N=100, noise=0.0 | 5.0秒 | 2.8 Å |
| N=100, noise=0.5 | 5.5秒 | 2.9 Å |
| N=100, precond | 8.0秒 | 2.7 Å |
| N=200, noise=0.0 | 10秒 | 2.7 Å |

**结论**: N=100是很好的平衡点

---

## 相关文档

- [Gaussian Distribution Score](../gaussian_distribution_score.md) - 方差预测的理论基础
- [Training Guide](../training/) - 如何训练支持方差预测的模型
- [Evaluation Metrics](../evaluation/) - 如何评估采样质量

---

## 贡献指南

如果你发现文档中的错误或有改进建议：

1. 在GitHub Issues中报告
2. 提交Pull Request（欢迎）
3. 联系维护者

---

**最后更新**: 2025-12-29  
**维护者**: BioEmu Team
