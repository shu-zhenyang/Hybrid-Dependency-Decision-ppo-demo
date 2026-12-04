"""Small CPU environment for exercising CHAMP's four dependent action heads."""

import torch

from champ import CLOUD, EDGE, LOCAL, Action, Observation


def _uplink_delay(context, links, power):
    received = power * (context["gain"] * links).sum(-1)
    ordered, indices = received.sort(dim=-1, descending=True)
    zero = torch.zeros_like(ordered[..., :1])
    stronger = torch.cat((zero, ordered.cumsum(-1)[..., :-1]), dim=-1)
    weaker = torch.cat((ordered.flip(-1).cumsum(-1).flip(-1)[..., 1:], zero), dim=-1)
    interference = 0.05 * stronger + weaker + 1.6e-13
    ordered_rate = (20e6 / 8e6) * torch.log2(1 + ordered / interference)
    rate = torch.zeros_like(received).scatter(-1, indices, ordered_rate)
    denominator = torch.where(rate > 0, rate, 1.0)
    return torch.where(rate > 0, context["size_mb"] / denominator, torch.inf)


def _backhaul_delay(offload, power):
    return power.new_tensor([0.0, 0.0, 0.04, 0.15])[offload]


def communication_features(context, offload, links, power):
    """Estimate normalized upload delay and deadline slack, each of shape [B, N]."""
    deadline = context["deadline_s"].clamp_min(1e-6)
    upload = _uplink_delay(context, links, power)
    remote = (offload == EDGE) | (offload == CLOUD)
    upload_ratio = (upload / deadline).clamp(0, 2) / 2
    slack = ((deadline - upload - _backhaul_delay(offload, power)) / deadline).clamp(-1, 1)
    return torch.where(remote, upload_ratio, 0.0), torch.where(remote, slack, 0.0)


class DemoEnv:
    users = 4
    aps = 2
    horizon = 8
    state_dim = users * (4 + aps) + 1
    power_bounds = (0.001, 0.2)

    def __init__(self, seed):
        self.rng = torch.Generator().manual_seed(seed)

    def reset(self):
        self.event = 0
        shape = (self.horizon, self.users)
        self.tasks = torch.rand(shape, generator=self.rng) < 0.8
        self.size_mb = (0.2 + 1.6 * torch.rand(shape, generator=self.rng)) * self.tasks
        self.workload = (0.3 + 2.0 * torch.rand(shape, generator=self.rng)) * self.tasks
        self.deadline = (0.25 + 0.95 * torch.rand(shape, generator=self.rng)) * self.tasks
        self.log_gain = torch.rand((*shape, self.aps), generator=self.rng)
        self.gain = 10 ** (-11 + 2 * self.log_gain)
        self.reward_bound = self.deadline.sum(-1).amax().item()
        return self._observation()

    def _observation(self):
        t = self.event
        task = self.tasks[t].unsqueeze(0)
        task_features = torch.stack((self.tasks[t].float(), self.size_mb[t] / 1.8,
                                     self.workload[t] / 2.3, self.deadline[t] / 1.2), dim=-1)
        user_features = torch.cat((task_features, self.log_gain[t]), dim=-1)
        state = torch.cat((user_features.flatten(), torch.tensor([t / (self.horizon - 1)])))
        context = {"gain": self.gain[t:t + 1], "size_mb": self.size_mb[t:t + 1],
                   "deadline_s": self.deadline[t:t + 1]}
        return Observation(state.unsqueeze(0), task, context)

    def step(self, action: Action):
        t = self.event
        offload, links, power, compute = action
        context = {"gain": self.gain[t:t + 1], "size_mb": self.size_mb[t:t + 1]}
        upload = _uplink_delay(context, links, power)
        local_latency = self.workload[t] / 1.5
        pool_capacity = torch.where(offload == EDGE, 5.0, 9.0)
        cpu_rate = pool_capacity * compute
        compute_time = self.workload[t] / cpu_rate.clamp_min(torch.finfo(cpu_rate.dtype).tiny)
        remote_latency = upload + _backhaul_delay(offload, power) + compute_time
        latency = torch.where(offload == LOCAL, local_latency, remote_latency)
        finished = self.tasks[t] & (latency <= self.deadline[t])
        completed = int(finished.sum())
        slack = torch.where(finished, self.deadline[t] - latency, 0.0).sum().item()
        reward = completed + slack / self.reward_bound if self.reward_bound > 0 else 0.0
        self.event += 1
        done = self.event == self.horizon
        observation = None if done else self._observation()
        return observation, reward, done, completed, int(self.tasks[t].sum())
