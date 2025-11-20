"""
LunarLander-v2 training using Simplified TRPO
For comparison with PPO
"""
import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import json
import os


class ActorCritic(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(ActorCritic, self).__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
        )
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
    def __init__(self, state_dim, action_dim):
        self.gamma = 0.99
        self.target_kl = 0.01
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.policy_old = ActorCritic(state_dim, action_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.optimizer_actor = torch.optim.Adam(self.policy.actor.parameters(), lr=3e-4)
        self.optimizer_critic = torch.optim.Adam(self.policy.critic.parameters(), lr=1e-3)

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
            return

        states = torch.stack(self.memory_states).to(self.device).detach()
        actions = torch.tensor(self.memory_actions).to(self.device).detach()
        old_log_probs = torch.tensor(self.memory_log_probs).to(self.device).detach()

        returns = []
        discounted_reward = 0
        for reward, done in zip(reversed(self.memory_rewards), reversed(self.memory_dones)):
            if done:
                discounted_reward = 0
            discounted_reward = reward + (self.gamma * discounted_reward)
            returns.insert(0, discounted_reward)

        returns = torch.tensor(returns).to(self.device).float()
        returns = (returns - returns.mean()) / (returns.std() + 1e-7)

        for _ in range(K_epochs):
            log_probs, state_values, dist_entropy = self.policy.evaluate(states, actions)
            advantages = returns - state_values.detach().squeeze()
            ratios = torch.exp(log_probs - old_log_probs)
            kl_div = (old_log_probs - log_probs).mean()

            surr_loss = -(ratios * advantages).mean()
            kl_penalty = 10.0 * torch.clamp(kl_div - self.target_kl, min=0.0) ** 2
            policy_loss = surr_loss + kl_penalty - 0.01 * dist_entropy.mean()

            self.optimizer_actor.zero_grad()
            policy_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.actor.parameters(), 0.5)
            self.optimizer_actor.step()

            value_loss = F.mse_loss(state_values.squeeze(), returns)
            self.optimizer_critic.zero_grad()
            value_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.critic.parameters(), 0.5)
            self.optimizer_critic.step()

            if kl_div.abs().item() > 4 * self.target_kl:
                break

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.memory_states = []
        self.memory_actions = []
        self.memory_log_probs = []
        self.memory_rewards = []
        self.memory_dones = []


def train_lunarlander_trpo():
    print(f"{'='*70}")
    print(f"TRPO Training on LunarLander-v2")
    print(f"{'='*70}\n")

    env = gym.make("LunarLander-v3")
    agent = SimplifiedTRPO(state_dim=env.observation_space.shape[0], action_dim=env.action_space.n)

    max_episodes = 2000
    update_timestep = 2000
    episode_rewards = []
    timesteps_list = []
    time_step = 0

    for episode in range(1, max_episodes + 1):
        state, _ = env.reset()
        episode_reward = 0

        for t in range(1000):
            time_step += 1
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            agent.store_transition(reward, done)
            episode_reward += reward
            state = next_state

            if time_step % update_timestep == 0:
                agent.update(K_epochs=10)

            if done:
                break

        episode_rewards.append(episode_reward)
        timesteps_list.append(time_step)

        if episode % 25 == 0:
            avg_reward = np.mean(episode_rewards[-100:]) if len(episode_rewards) >= 100 else np.mean(episode_rewards)
            print(f"Episode {episode:4d} | Timestep: {time_step:7d} | Avg Reward: {avg_reward:8.2f}")

        if len(episode_rewards) >= 100 and np.mean(episode_rewards[-100:]) >= 200:
            print(f"\nSOLVED at episode {episode}!")
            break

    save_dir = "models/LunarLander-v2-TRPO"
    os.makedirs(save_dir, exist_ok=True)

    if len(episode_rewards) >= 100:
        final_avg = np.mean(episode_rewards[-100:])
        best_avg = max([np.mean(episode_rewards[max(0, i-99):i+1])
                       for i in range(99, len(episode_rewards))])

        training_data = {
            'algorithm': 'TRPO',
            'episode_rewards': episode_rewards,
            'timesteps': timesteps_list,
            'final_avg': float(final_avg),
            'best_avg': float(best_avg)
        }
        with open(f"{save_dir}/training_data.json", 'w') as f:
            json.dump(training_data, f, indent=2)

    env.close()
    print(f"\nTRPO Training Complete!")
    return agent


if __name__ == "__main__":
    train_lunarlander_trpo()
