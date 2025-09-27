
# hppo_grid_speed.py
# Hybrid PPO: discrete (up/down/left/right) + per-branch continuous speed (0,1)
# Mask invalid discrete actions at borders; separate PPO-clip for discrete/continuous.
import math
import random
from dataclasses import dataclass
from typing import List
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

DEVICE = torch.device("cpu")

# -------------------------------
# Simple 2D environment
# -------------------------------
class GridSpeedEnv:
    """
    State s = [x, y, gx, gy] in [0,1]^4
    Discrete action a ∈ {0:up,1:down,2:left,3:right}
    Continuous parameter v ∈ (0,1)
    Movement: (dx,dy) = dir(a) * v, then clip to [0,1]
    Mask: if at border (e.g., y==1), the action 'up' is invalid
    Reward: shaped by distance improvement; +1 bonus on near goal

    起点在左下角附近，目标点在右上角，每次选择一个方向和对应的速度，边界为mask.

    """
    def __init__(self, max_steps=100, seed=0):
        self.max_steps = max_steps
        self.rng = np.random.default_rng(seed)
        self.reset()

    def _dist(self, p):
        return np.linalg.norm(self.goal - p)

    def reset(self):
        self.step_count = 0
        self.pos = np.array([0.1, 0.1], dtype=np.float32)
        self.goal = np.array([0.9, 0.9], dtype=np.float32)
        return self._get_obs()

    def _get_obs(self):
        return np.array([self.pos[0], self.pos[1], self.goal[0], self.goal[1]], dtype=np.float32)

    def action_mask(self):
        x, y = self.pos
        mask = np.ones(4, dtype=np.float32)
        eps = 1e-6
        if y >= 1.0 - eps: mask[0] = 0.0  # up invalid
        if y <= 0.0 + eps: mask[1] = 0.0  # down invalid
        if x <= 0.0 + eps: mask[2] = 0.0  # left invalid
        if x >= 1.0 - eps: mask[3] = 0.0  # right invalid
        return mask

    def step(self, a: int, v: float):
        assert 0 <= a <= 3
        v = float(np.clip(v, 0.0 + 1e-6, 1.0 - 1e-6))
        dir_map = {
            0: np.array([0.0, 1.0], dtype=np.float32),  # up
            1: np.array([0.0, -1.0], dtype=np.float32), # down
            2: np.array([-1.0, 0.0], dtype=np.float32), # left
            3: np.array([1.0, 0.0], dtype=np.float32),  # right
        }
        prev_dist = self._dist(self.pos)
        delta = dir_map[a] * v
        self.pos = np.clip(self.pos + delta, 0.0, 1.0)
        new_dist = self._dist(self.pos)
        rew = (prev_dist - new_dist)
        done = False
        self.step_count += 1
        if new_dist < 0.02:
            rew += 1.0
            done = True
        if self.step_count >= self.max_steps:
            done = True
        return self._get_obs(), float(rew), bool(done), {}

# -------------------------------
# Buffer
# -------------------------------
@dataclass
class Transition:
    s: np.ndarray
    a: int
    v: float
    mask: np.ndarray
    logp_d_old: float
    logp_c_old: float
    value: float
    reward: float
    done: bool

class RolloutBuffer:
    def __init__(self):
        self.data: List[Transition] = []
    def add(self, *args, **kwargs):
        self.data.append(Transition(*args, **kwargs))
    def clear(self):
        self.data.clear()
    def __len__(self): return len(self.data)


# -------------------------------
# Model: shared encoder + discrete head + per-branch Beta continuous head + value
# -------------------------------
class HybridPolicy(nn.Module):
    def __init__(self, state_dim=4, num_actions=4, hidden=128):
        super().__init__()
        self.num_actions = num_actions
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.discrete_head = nn.Linear(hidden, num_actions)  # 上下左右
        self.continuous_head = nn.Linear(hidden, num_actions * 2)  # alpha,beta per action
        self.v_head = nn.Linear(hidden, 1)

    def forward(self, s):
        h = self.encoder(s)
        logits = self.discrete_head(h)              # [B, K]
        cont_params = self.continuous_head(h)       # [B, K*2]
        value = self.v_head(h).squeeze(-1)          # [B]
        cont_params = cont_params.view(-1, self.num_actions, 2)     # [B, num_actions, 2]
        alpha = F.softplus(cont_params[..., 0]) + 1.0
        beta  = F.softplus(cont_params[..., 1]) + 1.0
        return logits, alpha, beta, value

    @staticmethod
    def masked_categorical(logits, mask):
        VERY_NEG = -1e9
        masked_logits = torch.where(mask > 0, logits, torch.full_like(logits, VERY_NEG))
        return torch.distributions.Categorical(logits=masked_logits)

    def act(self, s_np, mask_np):
        s = torch.tensor(s_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        mask = torch.tensor(mask_np, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        logits, alpha, beta, value = self.forward(s)

        # 先只对离散动作mask
        pi_d = self.masked_categorical(logits, mask)
        a = pi_d.sample()
        logp_d = pi_d.log_prob(a)

        # 取出索引 选择那一组连续动作的指定参数
        a_idx = a.item()
        alpha_sel = alpha[0, a_idx]
        beta_sel = beta[0, a_idx]
        dist_c = torch.distributions.Beta(alpha_sel, beta_sel)
        v = dist_c.sample()
        logp_c = dist_c.log_prob(v)

        # 最后只返回一个离散+对应的连续 .item tensor 转成 Python 标量
        return (a.item(), float(v.item())), float(logp_d.item()), float(logp_c.item()), float(value.item())

    def evaluate_logp_and_value(self, s_batch, a_batch, v_batch, mask_batch):
        logits, alpha, beta, value = self.forward(s_batch)
        pi_d = self.masked_categorical(logits, mask_batch)
        logp_d = pi_d.log_prob(a_batch)      # [B]
        ent_d  = pi_d.entropy()              # [B]

        idx = a_batch.view(-1,1)
        alpha_sel = alpha.gather(1, idx).squeeze(1)
        beta_sel  = beta.gather(1, idx).squeeze(1)
        dist_c = torch.distributions.Beta(alpha_sel, beta_sel)
        eps = 1e-6
        v_batch = v_batch.clamp(eps, 1.0 - eps)
        logp_c = dist_c.log_prob(v_batch)
        ent_c  = dist_c.entropy()
        return logp_d, logp_c, ent_d, ent_c, value

# -------------------------------
# GAE
# -------------------------------
def compute_gae(rewards, dones, values, gamma=0.99, lam=0.95):
    T = len(rewards)
    adv = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        nonterminal = 1.0 - float(dones[t])
        delta = rewards[t] + gamma * values[t+1] * nonterminal - values[t]
        gae = delta + gamma * lam * nonterminal * gae
        adv[t] = gae
    returns = adv + values[:-1]
    return adv, returns

# -------------------------------
# Training
# -------------------------------
def train(total_iters, steps_per_iter=2048, update_epochs=10, mini_batch_size=256,
          lr=3e-4, gamma=0.99, lam=0.95, clip_eps=0.2, vf_coef=0.5, entd_coef=0.01, entc_coef=0.001,
          seed=0):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    env = GridSpeedEnv(max_steps=100, seed=seed)
    policy = HybridPolicy().to(DEVICE)
    opt = optim.Adam(policy.parameters(), lr=lr)

    buf = RolloutBuffer()

    for it in range(total_iters):
        buf.clear()
        s = env.reset()
        mask = env.action_mask()
        values_for_gae = []

        for _ in range(steps_per_iter):
            (a, v), logp_d_old, logp_c_old, value = policy.act(s, mask)
            # print(a, v)
            s2, rew, done, _ = env.step(a, v)
            buf.add(s=np.copy(s), a=a, v=v, mask=np.copy(mask),
                    logp_d_old=logp_d_old, logp_c_old=logp_c_old,
                    value=value, reward=rew, done=done)
            s = s2
            mask = env.action_mask()
            values_for_gae.append(value)
            if done:
                s = env.reset()
                mask = env.action_mask()

        # bootstrap
        with torch.no_grad():
            s_t = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
            _, _, _, v_last = policy.forward(s_t)
            v_last = float(v_last.item())
        values_for_gae.append(v_last)

        rewards = np.array([tr.reward for tr in buf.data], dtype=np.float32)
        dones   = np.array([tr.done   for tr in buf.data], dtype=np.bool_)
        values  = np.array(values_for_gae, dtype=np.float32)
        adv, ret = compute_gae(rewards, dones, values, gamma, lam)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        s_batch    = torch.tensor(np.stack([tr.s for tr in buf.data]), dtype=torch.float32)
        a_batch    = torch.tensor(np.array([tr.a for tr in buf.data]), dtype=torch.int64)
        v_batch    = torch.tensor(np.array([tr.v for tr in buf.data]), dtype=torch.float32)
        mask_batch = torch.tensor(np.stack([tr.mask for tr in buf.data]), dtype=torch.float32)
        logp_d_old = torch.tensor(np.array([tr.logp_d_old for tr in buf.data]), dtype=torch.float32)
        logp_c_old = torch.tensor(np.array([tr.logp_c_old for tr in buf.data]), dtype=torch.float32)
        adv_batch  = torch.tensor(adv, dtype=torch.float32)
        ret_batch  = torch.tensor(ret, dtype=torch.float32)

        num_samples = s_batch.size(0)
        indices = np.arange(num_samples)

        for _ in range(update_epochs):
            np.random.shuffle(indices)
            for start in range(0, num_samples, mini_batch_size):
                end = start + mini_batch_size
                mb_idx = indices[start:end]
                mb_idx_t = torch.tensor(mb_idx, dtype=torch.long)

                logp_d, logp_c, ent_d, ent_c, v_pred = policy.evaluate_logp_and_value(
                    s_batch[mb_idx_t], a_batch[mb_idx_t], v_batch[mb_idx_t], mask_batch[mb_idx_t]
                )

                # 比例函数，比较现在和之前同一个动作的选择概率的变化程度，采用独立的动作部分
                rd = torch.exp(logp_d - logp_d_old[mb_idx_t])
                rc = torch.exp(logp_c - logp_c_old[mb_idx_t])

                obj_d = torch.min(rd * adv_batch[mb_idx_t],
                                  torch.clamp(rd, 1.0 - clip_eps, 1.0 + clip_eps) * adv_batch[mb_idx_t]).mean()
                obj_c = torch.min(rc * adv_batch[mb_idx_t],
                                  torch.clamp(rc, 1.0 - clip_eps, 1.0 + clip_eps) * adv_batch[mb_idx_t]).mean()
                v_loss = 0.5 * (ret_batch[mb_idx_t] - v_pred).pow(2).mean()
                entropy_loss = entd_coef * ent_d.mean() + entc_coef * ent_c.mean()
                loss = -(obj_d + obj_c) + vf_coef * v_loss - entropy_loss

                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)
                opt.step()

        avg_ret = float(ret_batch.mean().item())
        print(f"[Iter {it+1}] AvgReturn(target): {avg_ret:.3f} | Buffer: {len(buf)} | LastV: {v_last:.3f}")

    return policy

if __name__ == "__main__":
    train(total_iters=200, steps_per_iter=1024, update_epochs=5, mini_batch_size=256)