"""
CartPole training using Vanilla Policy Gradient (REINFORCE)
Simple baseline for comparison with PPO and A2C
"""
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import matplotlib.pyplot as plt
from collections import deque
import os
import json


class PolicyNetwork(nn.Module):
    """Simple policy network for REINFORCE"""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(PolicyNetwork, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return F.softmax(self.fc3(x), dim=-1)


class VanillaPG:
    """Vanilla Policy Gradient (REINFORCE)"""

    def __init__(self, state_dim, action_dim, lr=3e-4, gamma=0.99):
        self.gamma = gamma
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.policy = PolicyNetwork(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=lr)

        self.saved_log_probs = []
        self.rewards = []

    def select_action(self, state):
        state = torch.from_numpy(state).float().to(self.device)
        probs = self.policy(state)
        m = Categorical(probs)
        action = m.sample()
        self.saved_log_probs.append(m.log_prob(action))
        return action.item()

    def update(self):
        """Update policy using REINFORCE algorithm"""
        R = 0
        policy_loss = []
        returns = []

        # Calculate discounted returns
        for r in self.rewards[::-1]:
            R = r + self.gamma * R
            returns.insert(0, R)

        returns = torch.tensor(returns).to(self.device)

        # Normalize returns
        returns = (returns - returns.mean()) / (returns.std() + 1e-9)

        # Calculate loss
        for log_prob, R in zip(self.saved_log_probs, returns):
            policy_loss.append(-log_prob * R)

        # Update policy
        self.optimizer.zero_grad()
        policy_loss = torch.stack(policy_loss).sum()
        policy_loss.backward()
        self.optimizer.step()

        # Clear episode data
        del self.rewards[:]
        del self.saved_log_probs[:]

        return policy_loss.item()


def train_cartpole_vpg():
    """Train CartPole using Vanilla Policy Gradient"""

    print(f"{'='*70}")
    print(f"Vanilla Policy Gradient Training on CartPole-v1")
    print(f"Goal: Achieve scores > 475")
    print(f"{'='*70}\n")

    env = gym.make("CartPole-v1")

    agent = VanillaPG(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        lr=3e-4,
        gamma=0.99
    )

    print(f"State dimension: {env.observation_space.shape[0]}")
    print(f"Action dimension: {env.action_space.n}")
    print(f"Device: {agent.device}")
    print(f"Algorithm: Vanilla Policy Gradient (REINFORCE)")
    print(f"{'='*70}\n")

    max_episodes = 1000
    max_timesteps = 500
    log_interval = 50

    episode_rewards = []
    timesteps_list = []
    reward_window = deque(maxlen=100)
    best_avg_reward = 0
    time_step = 0

    print("Starting training...")
    print("Target: Average reward > 475 over 100 episodes\n")

    for episode in range(1, max_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0

        for t in range(max_timesteps):
            time_step += 1
            action = agent.select_action(state)
            state, reward, terminated, truncated, _ = env.step(action)

            agent.rewards.append(reward)
            episode_reward += reward

            if terminated or truncated:
                break

        # Update policy after each episode (REINFORCE)
        agent.update()

        episode_rewards.append(episode_reward)
        timesteps_list.append(time_step)
        reward_window.append(episode_reward)
        running_avg = np.mean(reward_window)

        # Logging
        if episode % log_interval == 0:
            avg_reward = np.mean(episode_rewards[-log_interval:])
            print(f"\n{'='*70}")
            print(f"Episode {episode:4d} | Timesteps: {time_step}")
            print(f"Avg Reward (last {log_interval}): {avg_reward:8.2f}")
            print(f"Running Avg (100): {running_avg:8.2f}")

            if running_avg >= 475:
                print(f"SOLVED! Average reward {running_avg:.2f} >= 475")
            print(f"{'='*70}")

        # Save best model
        if running_avg > best_avg_reward:
            best_avg_reward = running_avg
            save_dir = "models/CartPole-v1-VPG"
            os.makedirs(save_dir, exist_ok=True)
            torch.save(agent.policy.state_dict(), f"{save_dir}/vpg_cartpole.pth")

        # Early stopping if solved
        if running_avg >= 475 and episode >= 100:
            print(f"\n{'='*70}")
            print(f"CARTPOLE SOLVED!")
            print(f"Episode: {episode}")
            print(f"Average Reward: {running_avg:.2f}")
            print(f"{'='*70}\n")
            break

    # Save training data
    save_dir = "models/CartPole-v1-VPG"
    os.makedirs(save_dir, exist_ok=True)

    if len(episode_rewards) >= 100:
        final_avg = np.mean(episode_rewards[-100:])
        best_avg = max([np.mean(episode_rewards[max(0, i-99):i+1])
                       for i in range(99, len(episode_rewards))])
    else:
        final_avg = np.mean(episode_rewards)
        best_avg = final_avg

    training_data = {
        'algorithm': 'Vanilla PG',
        'episode_rewards': episode_rewards,
        'timesteps': timesteps_list,
        'final_avg': float(final_avg),
        'best_avg': float(best_avg)
    }

    with open(f"{save_dir}/training_data.json", 'w') as f:
        json.dump(training_data, f, indent=2)

    # Plot training curve
    plot_training_curve(episode_rewards, timesteps_list, save_dir)

    print(f"\n{'='*70}")
    print(f"Training completed!")
    print(f"Total episodes: {len(episode_rewards)}")
    print(f"Best average reward: {best_avg_reward:.2f}")
    print(f"Model saved to: {save_dir}/vpg_cartpole.pth")
    print(f"{'='*70}\n")

    env.close()
    return agent, episode_rewards


def plot_training_curve(episode_rewards, timesteps, save_dir):
    """Plot CartPole training curve"""

    plt.figure(figsize=(12, 6))

    plt.plot(timesteps, episode_rewards, alpha=0.3, label='Episode Reward')

    if len(episode_rewards) >= 100:
        running_avgs = []
        running_timesteps = []
        for i in range(len(episode_rewards)):
            start_idx = max(0, i - 99)
            running_avgs.append(np.mean(episode_rewards[start_idx:i+1]))
            running_timesteps.append(timesteps[i])
        plt.plot(running_timesteps, running_avgs, linewidth=2,
                label='Running Avg (100)', color='red')

    plt.axhline(y=475, color='green', linestyle='--', linewidth=2, label='Success Threshold')
    plt.axhline(y=500, color='blue', linestyle='--', linewidth=2, alpha=0.5, label='Max Score')

    plt.xlabel('Timesteps')
    plt.ylabel('Reward')
    plt.title('CartPole-v1 Training with Vanilla Policy Gradient')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(f"{save_dir}/training_curve.png", dpi=150)
    plt.close()

    print(f"Training curve saved to: {save_dir}/training_curve.png")


if __name__ == "__main__":
    print(f"\n{'='*70}")
    print("CARTPOLE TRAINING WITH VANILLA POLICY GRADIENT")
    print(f"{'='*70}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*70}\n")

    agent, rewards = train_cartpole_vpg()

    print(f"\n{'='*70}")
    print("TRAINING COMPLETE!")
    print(f"{'='*70}\n")
