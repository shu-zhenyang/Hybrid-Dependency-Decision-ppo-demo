# CHAMP · 条件混合动作掩码策略

[English](README.md)

本项目演示论文 *Dependency-Aware Hybrid Policy Optimization for Task-Oriented Multi-Tier Computing in NOMA-Enabled Cell-Free Networks* 的 CHAMP 算法。`champ.py` 在单个 PyTorch 文件中提供 DA-HAM 和 QA-HAM 两种卸载决策头。

## 运行 Demo

```bash
python -m pip install -r requirements.txt
python main.py
```

默认在 CPU 上为两种实例各训练 64 个回合，并在独立环境中各评估 8 个回合。两种实例使用相同的训练和评估场景。终端输出平均评估奖励、按时完成率和一次完整的四头动作。可用 `python main.py --episodes 1 --seed 7` 快速体验。

`demo_env.py` 包含 4 个用户、2 个接入点（AP），每回合有 8 个任务事件。环境包括随机任务到达、工作量、截止时间、可观测信道增益和简化的功率排序 SIC。奖励为按时完成数加上成功任务的截止余量之和，余量以该回合各事件截止时间总和的最大值归一化。输出指标对应此 Demo 环境。

## 条件决策与更新

| 动作头 | 条件决策 |
| --- | --- |
| Offload | DA-HAM 使用掩码后的分类 logits。QA-HAM 用 Kumaraswamy 分布三个等宽区间的概率质量表示 Local、Edge、Cloud。无任务用户固定为 Idle。 |
| Link | 给定卸载前缀，用 Bernoulli 为远程用户选择 AP 子集，允许空集。 |
| Power | 给定卸载与连接前缀，用 Beta 为至少连接一个 AP 的远程用户分配有界功率。 |
| Compute | 用完整通信前缀、估计上传时延和剩余时限生成 Dirichlet 浓度。Edge 与 Cloud 分池分配，单用户获得整池份额，空池跳过。 |

采样时用前向掩码执行动作依赖。PPO 更新时根据固定的历史动作前缀重建相同掩码，各头只统计有效随机分量的 log-prob 和熵。集中式 Critic 为四头提供共享的全局 GAE 优势，四头分别裁剪概率比，再求和优化。

## 接入自己的环境

```python
from champ import CHAMP, DACHAMPActor
from demo_env import DemoEnv, communication_features

env = DemoEnv(seed=7)
actor = DACHAMPActor(env.state_dim, env.users, env.aps, env.power_bounds, communication_features)
agent = CHAMP(actor, env.state_dim)
action, normalized_power, old_log_probs = actor.act(env.reset())
```

`QACHAMPActor` 使用相同接口。`Observation` 包含批量状态 `[B, state_dim]`、布尔任务掩码 `[B, N]` 和批量物理上下文。环境提供确定性的 `communication_features(context, offload, links, power)`，返回形状均为 `[B, N]` 的归一化上传时延和截止余量。`actor.act` 返回执行动作、回放所用的归一化 Beta 功率坐标，以及按 Offload、Link、Power、Compute 排列的四头 log-prob `[B, 4]`。`main.py` 展示如何按时间顺序收集 `Transition`，再调用 `agent.update(rollout)`。
