# CHAMP · Conditional Hybrid-Action Masked Policy

[简体中文](README.zh-CN.md)

This PyTorch demo implements the CHAMP algorithm from *Dependency-Aware Hybrid Policy Optimization for Task-Oriented Multi-Tier Computing in NOMA-Enabled Cell-Free Networks*. It includes the DA-HAM and QA-HAM offloading heads in a single algorithm file.

## Run the demo

```bash
python -m pip install -r requirements.txt
python main.py
```

The CPU demo trains each actor for 64 episodes by default and evaluates it on a separate stream of eight episodes. Both actors see the same training and evaluation scenarios. The terminal reports mean evaluation reward, on-time task completion, and an example of all four actions. Use `python main.py --episodes 1 --seed 7` for a quick run.

`demo_env.py` uses four users, two access points (APs), and eight task events per episode. It models random arrivals, workload, deadlines, observable channel gains, and simplified power-ordered SIC. The reward counts on-time completions and adds the successful tasks' deadline slack divided by the episode's maximum per-event sum of deadlines. The reported values describe this demo environment.

## Policy and update

| Head | Conditional decision |
| --- | --- |
| Offload | DA-HAM uses masked categorical logits. QA-HAM uses the probability masses of three equal-width Kumaraswamy intervals for Local, Edge, and Cloud. Users without tasks are assigned Idle. |
| Link | Independent Bernoulli decisions select the AP subset for each remote user given the offloading prefix. An empty subset is allowed. |
| Power | A Beta distribution conditioned on offloading and links assigns bounded uplink power to remote users with at least one AP. |
| Compute | The full communication prefix, estimated upload time, and remaining deadline slack determine Dirichlet concentrations. Edge and Cloud have separate pools. A singleton gets the full share and an empty pool is skipped. |

During rollout, forward masks enforce action dependencies. During PPO replay, fixed historical prefixes reconstruct the same masks. Only valid stochastic components contribute to each head's log probability and entropy. One centralized state-value critic supplies the same GAE advantage to all four heads. CHAMP clips each head's likelihood ratio separately and sums the four objectives.

## Use the algorithm with your environment

```python
from champ import CHAMP, DACHAMPActor
from demo_env import DemoEnv, communication_features

env = DemoEnv(seed=7)
actor = DACHAMPActor(env.state_dim, env.users, env.aps, env.power_bounds, communication_features)
agent = CHAMP(actor, env.state_dim)
action, normalized_power, old_log_probs = actor.act(env.reset())
```

`QACHAMPActor` has the same interface. `Observation` carries a batched state `[B, state_dim]`, a boolean task mask `[B, N]`, and batched physical context. Supply a deterministic `communication_features(context, offload, links, power)` callback that returns the normalized upload-delay and deadline-slack tensors `[B, N]`. `actor.act` returns the executed action, the normalized Beta coordinate used during replay, and the four log probabilities `[B, 4]` in Offload, Link, Power, Compute order. `main.py` shows how to collect chronological `Transition` records and call `agent.update(rollout)`.
