# MotionGuide 的运动指导与朝向纠偏

[English](method.md) · [实验结果](experiments.md)

## 1. 问题定义与方法概述

本文研究具有预训练动作跟踪能力的人形机器人如何学习速度指令控制，同时利用已有运动知识约束动作生成。速度指令定义为 $`c_t=(v_x^*,v_y^*,\omega_z^*)`$，分别表示目标前向速度、侧向速度和偏航角速度。控制策略根据机器人观测历史 $`h_t`$ 和指令 $`c_t`$ 输出关节动作 $`a_t\in\mathbb{R}^{n_a}`$，通过最大化速度任务回报学习闭环控制。

预训练 Motion Tracking 策略以未来参考运动为条件，其输入与速度指令具有不同的语义。本文通过世界模型建立两者之间的联系：首先由速度策略生成短期预测运动，再将预测运动编码为 Motion 教师的跟踪目标，最后用教师针对同一状态给出的动作指导速度策略。该过程使教师能够响应学生当前计划执行的运动，而无需为每个速度指令指定一个外部参考片段。

学生由速度编码器、运动编码器和共享解码器组成。训练时冻结独立的预训练运动跟踪策略和世界模型。速度策略在仿真器中采集数据，在世界模型中预测未来运动。教师根据预测运动给出当前动作的监督目标。

![教师根据学生预测的未来运动给出当前动作](../assets/motion_teacher.png)

## 2. 共享解码器的速度策略

设预训练 Motion 策略为

```math
z_t^M=E_M(g_t),\qquad
a_t^M=D(h_t^M,z_t^M),
```

其中，$`g_t`$ 为未来参考运动特征，$`h_t^M`$ 为 Motion 接口的观测历史，$`E_M`$ 和 $`D`$ 分别为 Motion 编码器和动作解码器。网络记号统一包含归一化与激活操作。

速度策略保留解码器 $`D`$，引入参数为 $`\theta`$ 的速度编码器 $`E_\theta`$：

```math
z_t^V=E_\theta(h_t^V,c_t),\qquad
a_t^V=\pi_\theta(h_t^V,c_t)
=D(h_t^V,z_t^V).
```

$`h_t^V`$ 是最近 $`L`$ 步的速度控制观测序列。主实验 `motionguide` 通过运动跟踪回报更新学生的 $`E_M`$ 和 $`D`$。速度任务的梯度通过解码器传给速度编码器。`rl_teacher` 使用相同的教师指导，关闭朝向纠偏。

## 3. 从速度控制生成预测运动目标

### 3.1 世界模型中的策略展开

从真实交互回放中采样状态 $`s_t`$、观测历史及环境上下文 $`\xi_t`$。冻结世界模型 $`F`$ 根据当前状态和学生动作预测下一状态：

```math
\begin{aligned}
\hat s_t&=s_t,\\[2pt]
\hat a_{t+i}^V&=\pi_\theta(\hat h_{t+i}^V,c_{t+i}),\\[2pt]
\hat s_{t+i+1}&=F(\hat s_{t+i},\hat a_{t+i}^V,\bar\xi_t),
\quad i=0,\ldots,H-1,
\end{aligned}
```

其中 $`\bar\xi_t`$ 为归一化上下文。每次状态预测后，使用预测状态和本步动作更新观测历史；速度指令按与真实采样一致的指令过程推进。得到的长度为 $`H`$ 的想象轨迹同时用于速度回报优化和教师目标构造。

### 3.2 运动目标的坐标表示

对于想象轨迹中的锚点 $`\tau`$，选择其后连续 $`K`$ 帧 $`\hat s_{\tau+1:\tau+K}`$，构成教师所需的未来运动。将状态写为 $`s=(p,R,v,\omega,q,\dot q)`$，分别表示根部位置、旋转、世界坐标系下的线速度与角速度，以及关节位置与速度。令 $`Y(R_\tau)`$ 为锚点的航向旋转矩阵，每个未来帧的特征定义为

```math
\begin{aligned}
\phi_{\tau,k}=\bigl[&
Y(R_\tau)^\top(p_{\tau+k}-p_\tau),\;
\rho\!\left(Y(R_\tau)^\top R_{\tau+k}\right),\\[2pt]
&R_{\tau+k}^\top v_{\tau+k},\;
R_{\tau+k}^\top\omega_{\tau+k},\;
q_{\tau+k},\;
0.1\dot q_{\tau+k}\bigr],
\end{aligned}
```

其中 $`\rho`$ 为旋转矩阵的六维表示；本节状态均取自预测轨迹，省略上标帽。教师目标为

```math
\hat g_\tau=\operatorname{concat}_{k=1}^{K}\phi_{\tau,k}.
```

这一表示与预训练 Motion 策略的参考特征保持一致：根部相对位置和姿态在锚点航向坐标系中表示，线速度与角速度在各未来帧的机体坐标系中表示。目标构造复用预训练特征变换及归一化方式，使预测运动可直接作为 Motion Encoder 的输入。

## 4. 同状态 Motion 教师监督

### 4.1 观测历史的接口转换

教师和学生需要在同一个身体状态下比较动作。两种接口的观测前部包含相同的本体感知量，但姿态条件不同：Motion 观测包含 $`\rho(R_{\mathrm{body}}^\top R_{\mathrm{ref}})`$，Velocity 观测包含自身航向相关特征。本文将学生已经历的运动作为历史参考，并在未来接上预测轨迹。因此，历史中各时刻的参考姿态等于该时刻的学生姿态，相对旋转为单位矩阵。

定义历史转换 $`\mathcal T`$：保留每帧的本体感知特征与上一动作，将最后六维替换为 $`\rho(I)`$，得到

```math
\hat h_\tau^M=\mathcal T(\hat h_\tau^V).
```

该转换在观测归一化之前执行，保留原始历史的时间顺序及回合边界。单位相对旋转表示当前身体姿态与所构造参考之间的旋转误差为零；机器人实际的倾斜与角速度仍由重力方向和角速度特征提供。

### 4.2 动作一致性目标

冻结教师以 $`\hat h_\tau^M`$ 和 $`\hat g_\tau`$ 为输入，输出锚点时刻的动作：

```math
\tilde a_\tau^M=
D^{\mathrm{teacher}}\!\left(\hat h_\tau^M,E_M^{\mathrm{teacher}}(\hat g_\tau)\right).
```

学生与教师动作对应相同的当前时刻，而教师使用未来预测运动作为条件。教师动作一致性损失为

```math
\mathcal L_{\mathrm{teacher}}=
\frac{\displaystyle\sum_{b=1}^{B}\sum_{i=0}^{H-K}
m_{b,i}\,\frac{1}{n_a}
\left\|\hat a_{b,t+i}^{V}-\operatorname{sg}(\tilde a_{b,t+i}^{M})\right\|_2^2}
{\displaystyle\max\!\left(1,\sum_{b=1}^{B}\sum_{i=0}^{H-K}m_{b,i}\right)}.
```

$`\operatorname{sg}`$ 表示停止梯度。有效性掩码 $`m_{b,i}`$ 要求窗口具有完整的 $`K`$ 帧未来，并且从展开起点至窗口末端均未触发预测终止判定。当前实现将软终止值小于 $`0.5`$ 视为有效，累积屏蔽终止后的窗口；不足 $`K`$ 帧的尾部不参与监督。教师目标分支整体停止梯度，包括预测目标构造及教师前向，学生动作分支保留梯度。

该目标度量学生动作与预训练 Motion 策略对同一预测运动的动作选择是否一致。参考来源和随机来源的速度指令均可获得这一监督，因为教师目标由学生预测运动构造。

## 5. 联合优化

### 5.1 速度任务目标

令 $`r_V(s,a,c)`$ 为速度任务奖励，$`d_i\in[0,1]`$ 为想象轨迹的软终止值。定义展开至第 $`i`$ 步前的存活权重

```math
w_0=1,\qquad w_i=\prod_{j=0}^{i-1}(1-d_j).
```

速度 Actor 的任务损失由有限跨度回报及末端价值估计构成：

```math
\mathcal L_{\mathrm{task}}=-\mathbb E\!\left[
\sum_{i=0}^{H-1}\gamma^i w_i\,
r_V(\hat s_{t+i+1},\hat a_{t+i}^V,c_{t+i})
+\gamma^H w_H V_\psi(x_{t+H})
\right],
```

其中 $`x`$ 为包含状态、指令及上下文的 Critic 特征。任务梯度通过冻结的世界模型和共享解码器传播至速度编码器。

### 5.2 参考条件对齐与总损失

沿用 Frozen Motion 基线在参考来源指令上的 latent 对齐。当指令来自参考运动时，以该参考目标的 Motion latent 为监督；随机指令不参与此项。记来源掩码为 $`r_{b,i}^{\mathrm{ref}}`$，则

```math
\mathcal L_{\mathrm{align}}=
\frac{\sum_{b,i}r_{b,i}^{\mathrm{ref}}
\left\|z_{b,i}^V-\operatorname{sg}(z_{b,i}^{M,\mathrm{ref}})\right\|_2^2/n_z}
{\max(1,\sum_{b,i}r_{b,i}^{\mathrm{ref}})}.
```

计算该辅助项时，对学生历史输入停止梯度，使其直接约束当前编码输出。其参考目标来自数据集，与教师动作一致性项使用的学生预测目标相互区分。

Velocity 接口的 Actor 目标为

```math
\boxed{\mathcal L_{\mathrm{actor}}=
\mathcal L_{\mathrm{task}}
+\lambda_{\mathrm{align}}\mathcal L_{\mathrm{align}}
+\lambda_{\mathrm{teacher}}\mathcal L_{\mathrm{teacher}}.}
```

Velocity Critic 使用速度任务奖励构造 TD($`\lambda`$) 目标并单独优化。教师动作误差作为 Actor 正则项。朝向纠偏组在重置时用当前航向初始化目标，按指令角速度积分更新，为 Velocity Actor 和 Critic 提供相对朝向，并在速度任务奖励中加入 $`2(\cos e_{\mathrm{heading}}-1)`$。

## 6. 训练与部署

每次迭代在两个接口采集交互并写入各自的回放。Velocity 分支采样历史窗口，在世界模型中展开学生轨迹，计算任务回报，并为具有完整未来的锚点查询教师动作。`rl_teacher` 同时训练 Motion Actor 和 Motion Critic。Frozen 对照保留 Motion 接口采样预算，只训练 Velocity Encoder 与 Velocity Critic。

当前设置中，控制频率为 50 Hz，历史长度 $`L=10`$，教师未来窗口 $`K=10`$，想象跨度 $`H=32`$；$`\lambda_{\mathrm{align}}=0.1`$，$`\lambda_{\mathrm{teacher}}=0.1`$。每条想象轨迹最多提供 $`H-K+1=23`$ 个教师监督窗口。教师查询复用任务优化的预测轨迹，无需另行收集教师控制的交互数据。

部署时，控制器由速度编码器和共享解码器组成：

```math
a_t=\pi_\theta(h_t^V,c_t).
```

机器人根据实时观测与速度指令闭环执行动作，世界模型预测和 Motion 教师查询均保留在训练阶段。
