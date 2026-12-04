"""Train and evaluate both CHAMP offloading heads on the same demo scenarios."""

import argparse

import torch

from champ import CHAMP, DACHAMPActor, QACHAMPActor, Transition
from demo_env import DemoEnv, communication_features


def train(actor_type, episodes, seed):
    torch.manual_seed(seed)
    env = DemoEnv(seed)
    actor = actor_type(env.state_dim, env.users, env.aps, env.power_bounds, communication_features)
    agent = CHAMP(actor, env.state_dim)
    rollout = []
    for episode in range(1, episodes + 1):
        observation = env.reset()
        with torch.no_grad():
            value = agent.value(observation.state)
        for _ in range(env.horizon):
            action, normalized_power, log_probs = actor.act(observation)
            next_observation, reward, done, _, _ = env.step(action)
            with torch.no_grad():
                next_value = torch.zeros_like(value) if done else agent.value(next_observation.state)
            rollout.append(Transition(
                observation, action, normalized_power, log_probs, reward, done, value, next_value,
            ))
            observation, value = next_observation, next_value
        if episode % 8 == 0 or episode == episodes:
            agent.update(rollout)
            rollout.clear()
    return actor


def evaluate(actor, seed, episodes=8):
    env = DemoEnv(seed)
    total_reward, completed, arrived = 0.0, 0, 0
    example = None
    max_connections = -1
    for _ in range(episodes):
        observation = env.reset()
        for _ in range(env.horizon):
            action, _, _ = actor.act(observation, deterministic=True)
            connections = int(action.links.sum())
            if connections > max_connections:
                example, max_connections = action, connections
            observation, reward, _, successes, tasks = env.step(action)
            total_reward += reward
            completed += successes
            arrived += tasks
    return total_reward / episodes, completed, arrived, example


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=64, help="Training episodes per actor (default: 64)")
    parser.add_argument("--seed", type=int, default=7, help="Training seed (default: 7)")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    torch.set_num_threads(1)
    tier_names = ("idle", "local", "edge", "cloud")
    for name, actor_type in (("DA-HAM", DACHAMPActor), ("QA-HAM", QACHAMPActor)):
        actor = train(actor_type, args.episodes, args.seed)
        reward, completed, arrived, example = evaluate(actor, args.seed + 1)
        print(f"{name}  mean evaluation reward {reward:.3f}  on-time completion {completed / max(arrived, 1):.1%} ({completed}/{arrived})")
        print("  Offload", [tier_names[tier] for tier in example.offload[0].tolist()])
        print("  AP links", example.links[0].int().tolist())
        print("  Power (W)", [round(value, 4) for value in example.power[0].tolist()])
        print("  Compute shares", [round(value, 4) for value in example.compute[0].tolist()])


if __name__ == "__main__":
    main()
