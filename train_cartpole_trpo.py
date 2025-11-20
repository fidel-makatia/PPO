"""
CartPole training using simplified TRPO (Trust Region Policy Optimization)
Simplified implementation for comparison with PPO
Note: TRPO is not in Stable-Baselines3 (deprecated in favor of PPO)
This is a simplified version that demonstrates the core TRPO concept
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


class ActorCritic(nn.Module):
    """Actor-Critic network for TRPO"""

    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(ActorCritic, self).__init__()

        # Actor network
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )

        # Critic network
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):
        action_probs = F.softmax(self.actor(state), dim=-1)
        state_value = self.critic(state)
        return action_probs, state_value

    def act(self, state):
        with torch.no_grad():
            action_probs, _ = self.forward(state)
            dist = Categorical(action_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        return action.item(), log_prob.item()

    def evaluate(self, states, actions):
        action_probs, state_values = self.forward(states)
        dist = Categorical(action_probs)

        action_log_probs = dist.log_prob(actions)
        dist_entropy = dist.entropy()

        return action_log_probs, state_values, dist_entropy


class SimplifiedTRPO:
    """Simplified TRPO using KL-constrained updates"""

    def __init__(self, state_dim, action_dim, lr_actor=3e-4, lr_critic=1e-3,
                 gamma=0.99, target_kl=0.01, max_grad_norm=0.5):
        self.gamma = gamma
        self.target_kl = target_kl
        self.max_grad_norm = max_grad_norm

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.policy_old = ActorCritic(state_dim, action_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer_actor = torch.optim.Adam(self.policy.actor.parameters(), lr=lr_actor)
        self.optimizer_critic = torch.optim.Adam(self.policy.critic.parameters(), lr=lr_critic)

        self.memory_states = []
        self.memory_actions = []
        self.memory_log_probs = []
        self.memory_rewards = []
        self.memory_dones = []

    def select_action(self, state):
        state = torch.FloatTensor(state).to(self.device)
        action, log_prob = self.policy_old.act(state)
        self.memory_states.append(state)
        self.memory_actions.append(action)
        self.memory_log_probs.append(log_prob)
        return action

    def store_transition(self, reward, done):
        self.memory_rewards.append(reward)
        self.memory_dones.append(done)

    def update(self, K_epochs=10):
        if len(self.memory_rewards) == 0:
            return {'policy_loss': 0, 'value_loss': 0, 'kl_div': 0}

        # Convert memory to tensors
        states = torch.stack(self.memory_states).to(self.device).detach()
        actions = torch.tensor(self.memory_actions).to(self.device).detach()
        old_log_probs = torch.tensor(self.memory_log_probs).to(self.device).detach()

        # Calculate returns (GAE)
        returns = []
        discounted_reward = 0
        for reward, done in zip(reversed(self.memory_rewards), reversed(self.memory_dones)):
            if done:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            returns.insert(0, discounted_reward)

        returns = torch.tensor(returns).to(self.device).float()

        # Normalize returns
        returns = (returns - returns.mean()) / (returns.std() + 1e-7)

        total_policy_loss = 0
        total_value_loss = 0
        total_kl = 0

        # TRPO-style updates with KL constraint
        for _ in range(K_epochs):
            # Evaluate old actions with current policy
            log_probs, state_values, dist_entropy = self.policy.evaluate(states, actions)

            # Calculate advantages
            advantages = returns - state_values.detach().squeeze()

            # Calculate policy ratio
            ratios = torch.exp(log_probs - old_log_probs)

            # KL divergence (approximation)
            kl_div = (old_log_probs - log_probs).mean()

            # TRPO objective: maximize advantage but constrain KL
            # Simplified: use penalty instead of hard constraint
            surr_loss = -(ratios * advantages).mean()
            kl_penalty = 10.0 * torch.clamp(kl_div - self.target_kl, min=0.0) ** 2

            policy_loss = surr_loss + kl_penalty - 0.01 * dist_entropy.mean()

            # Update actor
            self.optimizer_actor.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.actor.parameters(), self.max_grad_norm)
            self.optimizer_actor.step()

            # Update critic
            value_loss = F.mse_loss(state_values.squeeze(), returns)
            self.optimizer_critic.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.critic.parameters(), self.max_grad_norm)
            self.optimizer_critic.step()

            total_policy_loss += policy_loss.item()
            total_value_loss += value_loss.item()
            total_kl += kl_div.item()

            # Early stopping if KL divergence is too large
            if kl_div.abs().item() > 4 * self.target_kl:
                break

        # Copy new weights to old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Clear memory
        self.memory_states = []
        self.memory_actions = []
        self.memory_log_probs = []
        self.memory_rewards = []
        self.memory_dones = []

        return {
            'policy_loss': total_policy_loss / K_epochs,
            'value_loss': total_value_loss / K_epochs,
            'kl_div': total_kl / K_epochs
        }


def train_cartpole_trpo():
    """Train CartPole using Simplified TRPO"""

    print(f"{'='*70}")
    print(f"Simplified TRPO Training on CartPole-v1")
    print(f"Goal: Achieve scores > 475")
    print(f"{'='*70}\n")

    env = gym.make("CartPole-v1")

    # Create TRPO agent
    agent = SimplifiedTRPO(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        lr_actor=3e-4,
        lr_critic=1e-3,
        gamma=0.99,
        target_kl=0.01,  # Trust region size
        max_grad_norm=0.5
    )

    print(f"State dimension: {env.observation_space.shape[0]}")
    print(f"Action dimension: {env.action_space.n}")
    print(f"Device: {agent.device}")
    print(f"Target KL: 0.01")
    print(f"{'='*70}\n")

    # Training configuration
    max_episodes = 1000
    max_timesteps = 500
    update_timestep = 2000
    log_interval = 50

    # Training variables
    time_step = 0
    episode_rewards = []
    timesteps_list = []
    reward_window = deque(maxlen=100)
    best_avg_reward = 0

    print("Starting training...")
    print("Target: Average reward > 475 over 100 episodes\n")

    for episode in range(1, max_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0

        for t in range(max_timesteps):
            time_step += 1

            # Select action
            action = agent.select_action(state)

            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store transition
            agent.store_transition(reward, done)

            episode_reward += reward
            state = next_state

            # Update TRPO agent
            if time_step % update_timestep == 0:
                agent.update(K_epochs=10)

            if done:
                break

        # Store episode statistics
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
            save_dir = "models/CartPole-v1-TRPO"
            os.makedirs(save_dir, exist_ok=True)
            torch.save(agent.policy.state_dict(), f"{save_dir}/trpo_cartpole.pth")

        # Early stopping if solved
        if running_avg >= 475 and episode >= 100:
            print(f"\n{'='*70}")
            print(f"CARTPOLE SOLVED!")
            print(f"Episode: {episode}")
            print(f"Average Reward: {running_avg:.2f}")
            print(f"{'='*70}\n")
            break

    # Save training data
    save_dir = "models/CartPole-v1-TRPO"
    os.makedirs(save_dir, exist_ok=True)

    training_data = {
        'algorithm': 'TRPO (Simplified)',
        'episode_rewards': episode_rewards,
        'timesteps': timesteps_list,
        'final_avg': float(np.mean(episode_rewards[-100:])) if len(episode_rewards) >= 100 else 0,
        'best_avg': float(best_avg_reward)
    }

    with open(f"{save_dir}/training_data.json", 'w') as f:
        json.dump(training_data, f, indent=2)

    # Plot training curve
    plot_training_curves(episode_rewards, timesteps_list, save_dir)

    print(f"\n{'='*70}")
    print(f"Training completed!")
    print(f"Total episodes: {len(episode_rewards)}")
    print(f"Best average reward: {best_avg_reward:.2f}")
    print(f"Model saved to: {save_dir}/trpo_cartpole.pth")
    print(f"{'='*70}\n")

    env.close()
    return agent, episode_rewards


def plot_training_curves(episode_rewards, timesteps, save_dir):
    """Plot CartPole training curves"""

    plt.figure(figsize=(12, 6))

    # Plot individual episode rewards vs timesteps
    plt.plot(timesteps, episode_rewards, alpha=0.3, label='Episode Reward')

    # Plot running average
    if len(episode_rewards) >= 100:
        running_avgs = []
        running_timesteps = []
        for i in range(len(episode_rewards)):
            start_idx = max(0, i - 99)
            running_avgs.append(np.mean(episode_rewards[start_idx:i+1]))
            running_timesteps.append(timesteps[i])
        plt.plot(running_timesteps, running_avgs, linewidth=2, label='Running Avg (100)', color='red')

    # Add threshold lines
    plt.axhline(y=475, color='green', linestyle='--', linewidth=2, label='Success Threshold')
    plt.axhline(y=500, color='blue', linestyle='--', linewidth=2, alpha=0.5, label='Max Score')

    plt.xlabel('Timesteps')
    plt.ylabel('Reward')
    plt.title('CartPole-v1 Training with Simplified TRPO')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(f"{save_dir}/training_curve.png", dpi=150)
    plt.close()

    print(f"Training curve saved to: {save_dir}/training_curve.png")


if __name__ == "__main__":
    print(f"\n{'='*70}")
    print("CARTPOLE TRAINING WITH SIMPLIFIED TRPO")
    print(f"{'='*70}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*70}\n")

    # Train model
    agent, rewards = train_cartpole_trpo()

    print(f"\n{'='*70}")
    print("ALL DONE!")
    print(f"{'='*70}")
    print("Training completed successfully!")
    print(f"TRPO model saved and ready for comparison with PPO and A2C.")
    print(f"{'='*70}\n")
