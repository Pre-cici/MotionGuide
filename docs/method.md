# Motion guidance and heading correction

[中文](method.zh-CN.md) · [Experiments](experiments.md) · [Training commands](../scripts/README.md)

A reference clip describes how the joints move. A velocity command describes how the robot should travel. MotionGuide connects the two by predicting the motion that the velocity policy is about to produce and asking a pretrained tracker how to initiate it.

## Two control interfaces

Both interfaces use the same decoder $`D`$. The motion encoder $`E_M`$ maps a reference window $`g_t`$ to a latent vector. The velocity encoder $`E_V`$ takes ten observations $`h_t^V`$ and the command $`c_t=(v_x^*,v_y^*,\omega_z^*)`$. The two policies produce 29 joint actions.

```math
a_t^M = D(h_t^M,E_M(g_t)), \qquad a_t^V = D(h_t^V,E_V(h_t^V,c_t)).
```

The student starts with a pretrained motion encoder and decoder. A separate copy of the pretrained tracker remains frozen throughout training. The motion objective updates the student's motion encoder and decoder. During the velocity update, the decoder weights stay fixed and gradients pass through the decoder to the velocity encoder.

## Using predicted motion as a reference

![Velocity update with the frozen tracker and world model](../assets/motion_teacher.png)

From a state sampled from replay, the velocity policy and a frozen differentiable world model $`F`$ generate a 32-step rollout. The model predicts the next state from the current state, action and normalized environment context $`\xi`$.

```math
\hat s_{t+1}=F(\hat s_t, a_t^V, \xi).
```

Each step with ten future frames supplies a training example. At 50 Hz the teacher looks 0.20 s ahead. A complete rollout has at most 23 such windows. We discard a window if the predicted termination signal reaches 0.5 at any step from the start of the rollout through the end of the window.

The [reference builder](../src/unisupermimic/tasks/motion_tracking/g1/supermimic/motion.py) expresses root displacement and orientation relative to the student's heading at the start of each window. It expresses linear and angular velocities in each predicted body frame, then appends joint angles and joint velocities scaled by 0.1. For the tracker history, the student's past poses serve as their own reference. This preserves proprioception and previous actions while setting each relative orientation to the identity.

The tracker reads this history and the predicted window. It returns an action $`a_t^T`$ at the same instant as the student's action. The loss averages over valid windows $`\mathcal V`$ and joints.

```math
\mathcal L_T = \frac{1}{29\max(1,|\mathcal V|)}
\sum_{t\in\mathcal V}\left\|a_t^V-\operatorname{sg}(a_t^T)\right\|_2^2.
```

The stop-gradient operator $`\operatorname{sg}`$ keeps the teacher target fixed. The student still receives gradients through the world model from its velocity return.

## Heading feedback

![The heading target corrects the direction of travel after a yaw error](../assets/heading_feedback.png)

The tracker sees a reference in the robot's current heading frame. An error accumulated before that reference starts can persist even when the robot matches the commanded yaw rate. MotionGuide maintains a target heading across command changes. It starts at the robot's heading on reset and advances every 0.02 s.

```math
\psi_0^*=\psi_0,\qquad \psi_{t+1}^*=\psi_t^*+0.02\,\omega_{z,t}^*.
```

The actor observes the target orientation relative to the robot. The critic also receives heading information. The [velocity reward](../src/unisupermimic/tasks/velocity_tracking/g1/supermimic/mdp.py) includes $`2(\cos(\psi_t^*-\psi_t)-1)`$ before scaling the reward sum by the control interval.

## Training and inference

The [command sampler](../src/unisupermimic/tasks/velocity_tracking/g1/supermimic/commands.py) draws half of its commands from recorded motions. For the other half it samples uniformly within the command bounds and replaces 10% of those samples with a stop command. For clip-derived commands the [learner](../src/unisupermimic/rl/algos/supermimic/multi_interface_learner.py) also trains the velocity encoder to match the motion encoder's latent representation. The [MotionGuide preset](../src/unisupermimic/conf/supermimic/experiment/motionguide.yaml) combines the negative predicted return, latent alignment and teacher action loss.

```math
\mathcal L_V=\mathcal L_{\mathrm{task}}+0.1\,\mathcal L_{\mathrm{align}}+0.1\,\mathcal L_T.
```

At inference the controller updates its heading target and observation history, then runs the velocity encoder and shared decoder once. The world model and teacher are used during training. The motion interface remains available for following reference clips.
