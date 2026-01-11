# DPM-Solver-2 采样算法

> **本文档详细说明BioEmu中用于RNA结构生成的DPM-Solver-2采样算法的数学原理和实现细节。**

## 目录

- [概述](#概述)
- [数学基础](#数学基础)
- [算法流程](#算法流程)
- [核心公式](#核心公式)
- [实现细节](#实现细节)
- [参数说明](#参数说明)

---

## 概述

DPM-Solver (Diffusion Probabilistic Model Solver) 是一种高效的ODE/SDE求解器，专为扩散模型的快速采样设计。相比传统的Euler-Maruyama方法，DPM-Solver使用**二阶数值格式**，可以用50-100步达到一阶方法1000步的精度。

### 核心优势

1. **高效性**: 二阶精度，大幅减少采样步数
2. **准确性**: 基于变分原理的最优求解
3. **灵活性**: 支持确定性(ODE)和随机性(SDE)采样
4. **几何感知**: 对位置($\mathbb{R}^3$)和旋转(SO(3))使用不同处理

### 参考文献

- [DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling](https://arxiv.org/abs/2206.00927)
- [DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models](https://arxiv.org/abs/2211.01095)

---

## 数学基础

### VP-SDE前向过程

BioEmu使用**Variance Preserving SDE (VP-SDE)** 与**余弦噪声调度**：

$$
dx_t = f(t)x_t dt + g(t) dw_t
$$

其中：
- $f(t) = \frac{d \log \alpha_t}{dt}$ - drift系数
- $g(t) = \sqrt{\frac{d \sigma_t^2}{dt} - 2\frac{d \log \alpha_t}{dt}\sigma_t^2}$ - diffusion系数
- $\alpha_t, \sigma_t$ - 由余弦调度定义的信噪比参数

### 边缘分布

在时刻$t$，边缘分布为：
$$
p_t(x_t|x_0) = \mathcal{N}(x_t | \alpha_t x_0, \sigma_t^2 I)
$$

从$x_0$加噪得到$x_t$：
$$
x_t = \alpha_t x_0 + \sigma_t \epsilon, \quad \epsilon \sim \mathcal{N}(0, I)
$$

### 逆向SDE

从噪声去噪的逆向过程：
$$
dx_t = \left[ f(t)x_t - g(t)^2 \nabla_{x_t} \log p_t(x_t) \right] dt + g(t) d\bar{w}_t
$$

其中$\nabla_{x_t} \log p_t(x_t)$是**score function**（由神经网络$s_\theta(x_t, t)$预测）。

### 对数信噪比变换

DPM-Solver的关键创新是引入**对数信噪比**$\lambda_t$：
$$
\lambda_t = \log \frac{\alpha_t}{\sigma_t}
$$

在$\lambda$空间中，SDE简化为：
$$
\frac{dx_\lambda}{d\lambda} = \frac{\alpha_\lambda}{\sigma_\lambda} x_\lambda + \alpha_\lambda s_\theta(x_\lambda, \lambda)
$$

---

## 算法流程

### 伪代码

```python
# 初始化
x_T ~ N(0, I)  # 从先验分布采样
timesteps = [t_0, t_1, ..., t_N-1]  # t_0=0.999, t_N-1=0.001

for i in range(N-1):
    t = timesteps[i]
    
    # 1. 可选：注入随机噪声 (Stochastic Sampling)
    if noise > 0 and i > 0:
        t_hat = t - noise * dt
        x_hat = forward_sde_step(x, t -> t_hat)
    else:
        t_hat = t
        x_hat = x
    
    # 2. 评估score (第一次)
    s_t = score_model(x_hat, t_hat)
    
    # 3. 计算中间时刻 t_lambda
    lambda_t = log(alpha_t / sigma_t)
    lambda_next = log(alpha_next / sigma_next)
    lambda_mid = (lambda_t + lambda_next) / 2
    t_lambda = inverse_lambda(lambda_mid)
    
    # 4. 一阶更新到 t_lambda
    h = lambda_next - lambda_t
    x_lambda = (alpha_lambda / alpha_t) * x_hat + 
               sigma_lambda * sigma_t * (exp(h/2) - 1) * s_t
    
    # 5. 评估score (第二次)
    s_lambda = score_model(x_lambda, t_lambda)
    
    # 6. 二阶修正到 t_next
    x_next = (alpha_next / alpha_t) * x_hat + 
             sigma_next * sigma_lambda * (exp(h) - 1) * s_lambda

return x_0  # 返回去噪后的样本
```

### 流程图

```mermaid
graph TD
    A[初始化: x_T ~ N0,I] --> B[Loop i=0 to N-2]
    B --> C{noise > 0?}
    C -->|是| D[添加随机噪声: x_hat]
    C -->|否| E[x_hat = x]
    D --> F[评估 s_t = score_modelx_hat, t_hat]
    E --> F
    F --> G[计算中间时刻 t_λ]
    G --> H[一阶更新: x_λ]
    H --> I[评估 s_λ = score_modelx_λ, t_λ]
    I --> J[二阶修正: x_next]
    J --> K{i < N-2?}
    K -->|是| B
    K -->|否| L[返回 x_0]
```

---

## 核心公式

### 1. 对数信噪比 (Log-SNR)

定义：
$$
\lambda_t = \log \frac{\alpha_t}{\sigma_t}
$$

性质：
- $\lambda_t$ 随时间**单调递减** ($t$从1到0时，$\lambda$从负到正)
- 简化ODE形式，便于数值求解

### 2. 中间时刻计算

给定当前时刻$t$和下一时刻$t+\Delta t$，计算中间时刻$t_\lambda$：

$$
\begin{aligned}
\lambda_t &= \log \frac{\alpha_t}{\sigma_t} \\
\lambda_{t+\Delta t} &= \log \frac{\alpha_{t+\Delta t}}{\sigma_{t+\Delta t}} \\
\lambda_{\text{mid}} &= \frac{\lambda_t + \lambda_{t+\Delta t}}{2} \\
t_\lambda &= \lambda^{-1}(\lambda_{\text{mid}})
\end{aligned}
$$

对于**余弦调度**，逆变换公式为：
$$
f(\lambda) = -\frac{1}{2}\log(e^{-2\lambda} + 1)
$$
$$
\text{exponent} = f(\lambda) + \log\left(\cos\left(\frac{\pi s}{2(1+s)}\right)\right)
$$
$$
t = \frac{2(1+s)}{\pi} \arccos(e^{\text{exponent}}) - s
$$

### 3. 一阶更新公式

从$t$到$t_\lambda$:
$$
x_{t_\lambda} = \frac{\alpha_{t_\lambda}}{\alpha_t} x_t + \sigma_{t_\lambda} \sigma_t \left(e^{h_t/2} - 1\right) s_\theta(x_t, t)
$$

其中：
$$
h_t = \lambda_{t+\Delta t} - \lambda_t
$$

**物理意义**：
- 第一项：按信噪比缩放当前状态
- 第二项：沿score方向移动（去噪方向）

### 4. 二阶修正公式

从$t$到$t+\Delta t$（使用两次score信息）:
$$
x_{t+\Delta t} = \frac{\alpha_{t+\Delta t}}{\alpha_t} x_t + \sigma_{t+\Delta t} \sigma_{t_\lambda} \left(e^{h_t} - 1\right) s_\theta(x_{t_\lambda}, t_\lambda)
$$

**关键区别**：
- 使用$s_\theta(x_{t_\lambda}, t_\lambda)$而不是$s_\theta(x_t, t)$
- 系数从$e^{h_t/2} - 1$变为$e^{h_t} - 1$

### 5. SO(3)旋转更新

对于旋转矩阵$R \in SO(3)$，使用**Euler-Maruyama**更新：

$$
R_{t+\Delta t} = R_t \cdot \exp(\text{drift} \cdot \Delta t)
$$

其中drift为：
$$
\text{drift} = -\sigma_t^2 s_\theta^{\text{rot}}(R_t, t)
$$

$\exp: \mathfrak{so}(3) \to SO(3)$是指数映射（Rodrigues公式）。

**二阶修正**（线性外推）：
$$
s_{\text{ext}} = s_{t_\lambda} + \frac{1}{2} \frac{s_{t_\lambda} - s_t}{t_\lambda - t} \Delta t
$$

---

## 实现细节

### 位置更新代码

```python
# 计算 lambda 值
alpha_t, sigma_t = pos_sde.mean_coeff_and_std(x=batch.pos, t=t_hat, batch_idx=batch_idx)
lambda_t = torch.log(alpha_t / sigma_t)

alpha_t_next, sigma_t_next = pos_sde.mean_coeff_and_std(x=batch.pos, t=t+dt, batch_idx=batch_idx)
lambda_t_next = torch.log(alpha_t_next / sigma_t_next)

h_t = lambda_t_next - lambda_t

# 计算中间时刻
lambda_t_middle = (lambda_t + lambda_t_next) / 2
t_lambda = _t_from_lambda(sde=pos_sde, lambda_t=lambda_t_middle)

alpha_t_lambda, sigma_t_lambda = pos_sde.mean_coeff_and_std(x=batch.pos, t=t_lambda, batch_idx=batch_idx)

# 一阶更新
u = (
    alpha_t_lambda / alpha_t * batch_hat.pos
    + sigma_t_lambda * sigma_t * (torch.exp(h_t / 2) - 1) * score["pos"]
)

# 评估中间点score
score_u = get_score(batch=batch_u, t=t_lambda, sdes=sdes, score_model=score_model)

# 二阶修正
pos_next = (
    alpha_t_next / alpha_t * batch_hat.pos
    + sigma_t_next * sigma_t_lambda * (torch.exp(h_t) - 1) * score_u["pos"]
)
```

### 旋转更新代码

```python
# Euler-Maruyama predictor (无噪声 = ODE)
so3_predictor = EulerMaruyamaPredictor(
    corruption=so3_sde, 
    noise_weight=0.0,  # ODE模式
    marginal_concentration_factor=1.0
)

# 计算drift
drift, _ = so3_predictor.reverse_drift_and_diffusion(
    x=batch_hat.node_orientations,
    score=score["node_orientations"],
    t=t_hat,
    batch_idx=batch_idx,
)

# 更新（在SO(3)上）
sample, _ = so3_predictor.update_given_drift_and_diffusion(
    x=batch_hat.node_orientations,
    drift=drift,
    diffusion=0.0,
    dt=t_lambda[0] - t_hat[0],
)

# 二阶修正（外推）
dt_hat = t + dt - t_hat
node_score = (
    score_u["node_orientations"]
    + 0.5 * (score_u["node_orientations"] - score["node_orientations"])
    / (t_lambda[0] - t_hat[0]) * dt_hat[0]
)
```

---

## 参数说明

### 采样参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `N` | int | 100 | 去噪步数（越大越精确，越慢）|
| `max_t` | float | 0.999 | 起始噪声水平（接近1）|
| `eps_t` | float | 0.001 | 终止噪声水平（接近0）|
| `noise` | float | 0.0 | 随机性参数 (0=ODE, >0=SDE) |
| `record_grad_steps` | set | {} | 需要记录梯度的步数（用于分析）|

### 参数选择指南

#### 步数 `N`

- **10-20步**: 快速预览（质量较低）
- **50-100步**: 标准采样（推荐）
- **200+步**: 高质量采样（边际收益递减）

**经验法则**: DPM-Solver-2的50步 ≈ Euler的500步

#### 噪声参数 `noise`

```python
noise = 0.0  # Probability Flow ODE
```
- **优点**: 确定性，可复现
- **缺点**: 多样性差，倾向于mode collapse
- **用途**: 单结构预测，快速验证

```python
noise = 0.5  # Stochastic SDE
```
- **优点**: 生成多样的ensemble
- **缺点**: 需要更多采样次数
- **用途**: Ensemble生成，不确定性量化

**推荐值**:
- 单结构: `noise=0.0`
- Ensemble (K=10): `noise=0.3-0.5`
- Ensemble (K=50): `noise=0.5-1.0`

#### 时间范围 `[eps_t, max_t]`

```python
max_t = 0.999  # 接近纯噪声
eps_t = 0.001  # 接近干净数据
```

**不要设置为**：
- `max_t = 1.0`: 会导致数值不稳定
- `eps_t = 0.0`: score在$t=0$未定义

---

## 对比：DPM vs Euler

| 特性 | DPM-Solver-2 | Euler-Maruyama |
|------|-------------|----------------|
| **收敛阶数** | 二阶 | 一阶 |
| **步数需求** | 50-100 | 500-1000 |
| **score评估次数/步** | 2次 | 1次 |
| **总score评估** | ~100次 | ~1000次 |
| **采样时间** | ~5秒 | ~50秒 |
| **精度** | 高 | 中等 |
| **实现复杂度** | 中等 | 简单 |

**结论**: DPM-Solver在速度和精度上都优于Euler，是生产环境的首选。

---

## 调试技巧

### 1. 检查Score数值稳定性

```python
# 在采样循环中添加
if torch.isnan(score["pos"]).any():
    print(f"NaN in score at step {i}, t={t[0]:.4f}")
    # 检查模型输出和归一化
```

### 2. 可视化去噪轨迹

```python
trajectory = []
for i in range(N-1):
    trajectory.append(batch.pos.clone().cpu())
    # ... 采样步骤
# 保存trajectory用于分析
```

### 3. Lambda空间监控

```python
lambdas = []
for i in range(N-1):
    lambda_t = torch.log(alpha_t / sigma_t)
    lambdas.append(lambda_t.mean().item())
# 绘制lambda vs time曲线，应该单调递增
```

---

## 常见问题

### Q: 为什么位置用DPM，旋转用Euler？

**A**: DPM-Solver基于VP-SDE的特殊结构设计，这种结构天然适合欧氏空间。SO(3)流形上的几何复杂性使得推广DPM变得困难，而Euler-Maruyama在流形上有成熟的理论（Lie群指数映射）。

### Q: 二阶方法为什么只评估2次score？

**A**: DPM-Solver不是通用的Runge-Kutta方法，而是利用VP-SDE的特殊结构设计的。在$\lambda$空间，ODE是半线性的，允许使用线性多步法（类似梯形法则）只需2次评估。

### Q: 如何选择`noise`参数？

**A**: 取决于应用：
- **结构预测**（单个最优结构）: `noise=0.0`
- **不确定性量化**（置信区间）: `noise=0.3-0.5`
- **Ensemble采样**（多样性）: `noise=0.5-1.0`

### Q: 能否进一步减少步数？

**A**: 可以，但有限：
- **DPM-Solver-3**: 三阶方法，~30步，但实现复杂
- **Guided Diffusion**: 使用classifier guidance，~20步，需要额外训练
- **Distillation**: 知识蒸馏到少步模型，~5步，训练成本高

对RNA这种复杂系统，50-100步是很好的平衡点。

---

## 参考代码

完整实现见 [`bioemu/denoiser.py`](file:///home/u5cs/wanli.u5cs/bioemu/src/bioemu/denoiser.py)：
- `dpm_solver()`: 标准DPM-Solver-2实现
- `dpm_solver_preconditioned()`: 支持方差预测的版本
- `EulerMaruyamaPredictor`: Euler-Maruyama预测器（SO(3)）
- `_t_from_lambda()`: Lambda到时间的逆变换

---

**文档版本**: v1.0  
**最后更新**: 2025-12-29  
**作者**: BioEmu Team
