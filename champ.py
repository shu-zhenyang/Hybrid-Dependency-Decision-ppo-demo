"""Conditional Hybrid-Action Masked Policy (CHAMP) in PyTorch."""

import math
from typing import Callable, NamedTuple

import torch
from torch import Tensor, nn
from torch.distributions import Bernoulli, Beta, Categorical, Dirichlet
from torch.nn import functional as F


IDLE, LOCAL, EDGE, CLOUD = range(4)
HEADS = ("offload", "link", "power", "compute")


class Observation(NamedTuple):
    state: Tensor
    task_mask: Tensor
    physical_context: dict[str, Tensor]


class Action(NamedTuple):
    offload: Tensor
    links: Tensor
    power: Tensor
    compute: Tensor


class Transition(NamedTuple):
    observation: Observation
    action: Action
    normalized_power: Tensor
    log_probs: Tensor
    reward: float
    done: bool
    value: Tensor
    next_value: Tensor


CommunicationFeatures = Callable[
    [dict[str, Tensor], Tensor, Tensor, Tensor], tuple[Tensor, Tensor]
]


def _remote(offload):
    return (offload == EDGE) | (offload == CLOUD)


def _masked_sum(value, mask):
    return torch.where(mask, value, 0.0).flatten(1).sum(-1)


def _masked_mean(value, mask):
    count = mask.expand_as(value).flatten(1).sum(-1)
    return _masked_sum(value, mask) / count.clamp_min(1)


def _remote_pools(offload):
    for row, tiers in enumerate(offload):
        for tier in (EDGE, CLOUD):
            yield row, (tiers == tier).nonzero(as_tuple=True)[0]


def _pool_statistics(concentration, action):
    scores = concentration.new_zeros(concentration.size(0))
    entropies = torch.zeros_like(scores)
    counts = torch.zeros_like(scores)
    for row, members in _remote_pools(action.offload):
        if members.numel() <= 1:
            continue
        distribution = Dirichlet(concentration[row, members])
        share = action.compute[row, members]
        scores[row] += distribution.log_prob(share)
        entropies[row] += distribution.entropy()
        counts[row] += 1
    return scores, entropies / counts.clamp_min(1)


class _ConditionalActor(nn.Module):
    """Shared four-head policy with batched observations and actions."""

    def __init__(self, state_dim, users, aps, power_bounds,
                 communication_features: CommunicationFeatures, hidden_width=64):
        super().__init__()
        self.users, self.aps = users, aps
        self.min_power, self.max_power = power_bounds
        self.communication_features = communication_features
        self.state_encoder = self._encoder(state_dim, hidden_width)
        self.offload_encoder = self._encoder(4 * users, hidden_width)
        self.offload_link_encoder = self._encoder((4 + aps) * users, hidden_width)
        self.communication_encoder = self._encoder((6 + aps) * users, hidden_width)
        self.link_head = self._head(2 * hidden_width, hidden_width, users * aps)
        self.power_head = self._head(2 * hidden_width, hidden_width, 2 * users)
        self.compute_head = self._head(2 * hidden_width + 2 * users, hidden_width, users)

    @staticmethod
    def _head(input_dim, width, output_dim):
        return nn.Sequential(nn.Linear(input_dim, width), nn.ReLU(), nn.Linear(width, output_dim))

    @staticmethod
    def _encoder(input_dim, width):
        return nn.Sequential(nn.Linear(input_dim, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU())

    @staticmethod
    def _legal_distribution(logits, task_mask):
        active = task_mask.unsqueeze(-1)
        legal = torch.cat((~active, active.expand(-1, -1, 3)), dim=-1)
        return Categorical(logits=logits.masked_fill(~legal, -torch.inf))

    def _link_distribution(self, hidden, offload):
        one_hot = F.one_hot(offload, num_classes=4).to(hidden.dtype).flatten(1)
        encoded = self.offload_encoder(one_hot)
        logits = self.link_head(torch.cat((hidden, encoded), dim=-1))
        return Bernoulli(logits=logits.reshape(-1, self.users, self.aps)), one_hot

    def _power_distribution(self, hidden, offload_code, links):
        prefix = torch.cat((offload_code, links.flatten(1)), dim=-1)
        encoded = self.offload_link_encoder(prefix)
        logits = self.power_head(torch.cat((hidden, encoded), dim=-1))
        shapes = F.softplus(logits.reshape(-1, self.users, 2)) + 1e-4
        return Beta(*shapes.unbind(-1)), prefix

    def _compute_concentration(self, hidden, prefix, offload, links, power,
                               normalized_power, power_valid, physical_context):
        with torch.no_grad():
            upload, slack = self.communication_features(physical_context, offload, links, power)
        encoded = self.communication_encoder(torch.cat((
            prefix, torch.where(power_valid, normalized_power, 0.0), power_valid.to(hidden.dtype),
        ), dim=-1))
        return F.softplus(self.compute_head(torch.cat((hidden, encoded, upload, slack), dim=-1))) + 1e-4

    @staticmethod
    def _statistics(distributions, concentration, task_mask, action, normalized_power):
        offload_dist, link_dist, power_dist = distributions
        remote = _remote(action.offload)
        power_valid = remote & action.links.bool().any(-1)
        # An interior placeholder keeps inactive Beta log densities finite before masking.
        unit_power = torch.where(power_valid, normalized_power, 0.5)
        bounds = torch.finfo(unit_power.dtype)
        unit_power = unit_power.clamp(bounds.tiny, 1 - bounds.eps / 2)
        compute_log_prob, compute_entropy = _pool_statistics(concentration, action)
        log_probs = torch.stack((
            _masked_sum(offload_dist.log_prob(action.offload), task_mask),
            _masked_sum(link_dist.log_prob(action.links), remote.unsqueeze(-1)),
            _masked_sum(power_dist.log_prob(unit_power), power_valid),
            compute_log_prob,
        ), dim=-1)
        entropy = torch.stack((
            _masked_mean(offload_dist.entropy(), task_mask),
            _masked_mean(link_dist.entropy(), remote.unsqueeze(-1)),
            _masked_mean(power_dist.entropy(), power_valid),
            compute_entropy,
        ), dim=-1)
        return log_probs, entropy

    @torch.no_grad()
    def act(self, observation: Observation, deterministic=False):
        """Return executed action, normalized power and four rollout log probabilities."""
        hidden = self.state_encoder(observation.state)
        offload_dist = self._offload_distribution(hidden, observation.task_mask)
        offload = offload_dist.probs.argmax(-1) if deterministic else offload_dist.sample()
        remote = _remote(offload)

        link_dist, offload_code = self._link_distribution(hidden, offload)
        links = (link_dist.probs > 0.5).to(hidden.dtype) if deterministic else link_dist.sample()
        links = links * remote.unsqueeze(-1)
        power_valid = remote & links.bool().any(-1)

        power_dist, prefix = self._power_distribution(hidden, offload_code, links)
        unit_power = power_dist.mean if deterministic else power_dist.sample()
        normalized_power = torch.where(power_valid, unit_power, 0.0)
        watts = self.min_power + (self.max_power - self.min_power) * normalized_power
        power = torch.where(power_valid, watts, 0.0)

        concentration = self._compute_concentration(
            hidden, prefix, offload, links, power, normalized_power, power_valid,
            observation.physical_context,
        )
        compute = torch.zeros_like(concentration)
        for row, members in _remote_pools(offload):
            if members.numel() == 1:
                compute[row, members] = 1.0
            elif members.numel() > 1:
                pool = Dirichlet(concentration[row, members])
                shares = pool.mean if deterministic else pool.sample()
                shares = shares.clamp_min(torch.finfo(shares.dtype).tiny)
                compute[row, members] = shares / shares.sum()

        action = Action(offload, links, power, compute)
        log_probs, _ = self._statistics(
            (offload_dist, link_dist, power_dist), concentration, observation.task_mask,
            action, normalized_power,
        )
        return action, normalized_power, log_probs

    def evaluate_actions(self, observation: Observation, action: Action, normalized_power: Tensor):
        """Rebuild the distributions on fixed historical prefixes and supports."""
        action = Action(*(part.detach() for part in action))
        normalized_power = normalized_power.detach()
        hidden = self.state_encoder(observation.state)
        offload_dist = self._offload_distribution(hidden, observation.task_mask)
        link_dist, offload_code = self._link_distribution(hidden, action.offload)
        power_dist, prefix = self._power_distribution(hidden, offload_code, action.links)
        power_valid = _remote(action.offload) & action.links.bool().any(-1)
        concentration = self._compute_concentration(
            hidden, prefix, action.offload, action.links, action.power, normalized_power,
            power_valid, observation.physical_context,
        )
        return self._statistics(
            (offload_dist, link_dist, power_dist), concentration, observation.task_mask,
            action, normalized_power,
        )


class DACHAMPActor(_ConditionalActor):
    """DA-HAM with direct categorical offloading logits."""

    def __init__(self, state_dim, users, aps, power_bounds,
                 communication_features: CommunicationFeatures, hidden_width=64):
        super().__init__(state_dim, users, aps, power_bounds, communication_features, hidden_width)
        self.offload_head = nn.Linear(hidden_width, 4 * users)

    def _offload_distribution(self, hidden, task_mask):
        logits = self.offload_head(hidden).reshape(-1, self.users, 4)
        return self._legal_distribution(logits, task_mask)


def _log1mexp(value):
    """Compute log(1 - exp(value)) without evaluating unstable unused branches."""
    left = value < -math.log(2.0)
    result = torch.empty_like(value)
    result[left] = torch.log1p(-value[left].exp())
    result[~left] = torch.log(-torch.expm1(value[~left]))
    return result


class QACHAMPActor(_ConditionalActor):
    """QA-HAM with three Kumaraswamy interval masses for active offloading."""

    def __init__(self, state_dim, users, aps, power_bounds,
                 communication_features: CommunicationFeatures, hidden_width=64):
        super().__init__(state_dim, users, aps, power_bounds, communication_features, hidden_width)
        self.offload_head = nn.Linear(hidden_width, 2 * users)
        nn.init.zeros_(self.offload_head.weight)
        nn.init.constant_(self.offload_head.bias, math.log(math.expm1(1.0 - 1e-4)))

    def _offload_distribution(self, hidden, task_mask):
        shapes = F.softplus(self.offload_head(hidden).reshape(-1, self.users, 2)).double() + 1e-4
        a, b = shapes.unbind(-1)
        bounds = shapes.new_tensor([1 / 3, 2 / 3]).log()
        # S(x) = (1 - x**a)**b. The tier masses are 1-S(lo), S(lo)-S(hi), S(hi).
        log_low, log_high = (b.unsqueeze(-1) * _log1mexp(a.unsqueeze(-1) * bounds)).unbind(-1)
        log_middle = log_low + torch.log(-torch.expm1(log_high - log_low))
        logits = torch.stack((torch.zeros_like(log_low), _log1mexp(log_low), log_middle, log_high), dim=-1)
        return self._legal_distribution(logits.to(hidden.dtype), task_mask)


def _gae(rewards, values, next_values, dones, gamma, gae_lambda):
    continuation = (~dones).to(values.dtype)
    deltas = rewards + gamma * continuation * next_values - values
    advantages = torch.zeros_like(rewards)
    carry = values.new_zeros(())
    for step in reversed(range(rewards.numel())):
        carry = deltas[step] + gamma * gae_lambda * continuation[step] * carry
        advantages[step] = carry
    return advantages, advantages + values


class CHAMP:
    """On-policy PPO with one centralized critic and four clipped head objectives."""

    def __init__(self, actor, state_dim, hidden_width=64, learning_rate=3e-4,
                 gamma=0.99, gae_lambda=0.95, clip_ratio=0.2, entropy_coef=0.01,
                 epochs=5, minibatch_size=64):
        self.actor = actor
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_width), nn.ReLU(),
            nn.Linear(hidden_width, hidden_width), nn.ReLU(), nn.Linear(hidden_width, 1),
        )
        for layer in self.critic:
            if isinstance(layer, nn.Linear):
                nn.init.orthogonal_(layer.weight)
                nn.init.zeros_(layer.bias)
        parameter = next(actor.parameters())
        self.critic.to(device=parameter.device, dtype=parameter.dtype)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=learning_rate, eps=1e-5)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=learning_rate, eps=1e-5)
        self.gamma, self.gae_lambda = gamma, gae_lambda
        self.clip_ratio, self.entropy_coef = clip_ratio, entropy_coef
        self.epochs, self.minibatch_size = epochs, minibatch_size

    def value(self, state):
        return self.critic(state).squeeze(-1)

    def update(self, rollout: list[Transition]):
        """Optimize a chronological on-policy rollout containing one event per transition."""
        observations, actions, normalized_power, old_log_probs, rewards, dones, values, next_values = zip(*rollout)
        state = torch.cat([obs.state for obs in observations])
        task_mask = torch.cat([obs.task_mask for obs in observations])
        context = {key: torch.cat([obs.physical_context[key] for obs in observations])
                   for key in observations[0].physical_context}
        action = Action(*(torch.cat(parts) for parts in zip(*actions)))
        normalized_power = torch.cat(normalized_power)
        old_log_probs = torch.cat(old_log_probs).detach()
        with torch.no_grad():
            advantages, targets = _gae(
                state.new_tensor(rewards), torch.cat(values), torch.cat(next_values),
                torch.tensor(dones, dtype=torch.bool, device=state.device), self.gamma, self.gae_lambda,
            )
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-5)

        for _ in range(self.epochs):
            order = torch.randperm(len(rollout), device=state.device)
            for index in order.split(self.minibatch_size):
                observation = Observation(state[index], task_mask[index], {key: x[index] for key, x in context.items()})
                historical_action = Action(*(part[index] for part in action))
                log_probs, entropy = self.actor.evaluate_actions(observation, historical_action, normalized_power[index])
                ratio = (log_probs - old_log_probs[index]).clamp(-10, 10).exp()
                advantage = advantages[index, None]
                clipped = ratio.clamp(1 - self.clip_ratio, 1 + self.clip_ratio)
                surrogate = torch.minimum(ratio * advantage, clipped * advantage)
                actor_loss = -(surrogate + self.entropy_coef * entropy).sum(-1).mean()
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
                self.actor_optimizer.step()

                critic_loss = F.mse_loss(self.value(observation.state), targets[index])
                self.critic_optimizer.zero_grad()
                critic_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
                self.critic_optimizer.step()
