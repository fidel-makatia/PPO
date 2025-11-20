"""
LunarLander-v2 training using Stable-Baselines3 PPO
More challenging environment to demonstrate PPO's strengths
"""
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import os
import matplotlib.pyplot as plt
from collections import deque
import json


class ProgressCallback(BaseCallback):
    """Callback for logging training progress"""

    def __init__(self, check_freq=1000, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.reward_window = deque(maxlen=100)
        self.timesteps = []

    def _on_step(self):
        if len(self.locals['infos']) > 0:
            for info in self.locals['infos']:
                if 'episode' in info:
                    episode_reward = info['episode']['r']
                    episode_length = info['episode']['l']
                    self.episode_rewards.append(episode_reward)
                    self.episode_lengths.append(episode_length)
                    self.reward_window.append(episode_reward)
                    self.timesteps.append(self.num_timesteps)

                    if len(self.episode_rewards) % 25 == 0:
                        avg_reward = np.mean(list(self.reward_window))
                        print(f"\n{'='*70}")
                        print(f"Episode {len(self.episode_rewards):4d} | Timestep: {self.num_timesteps}")
                        print(f"Episode Reward: {episode_reward:.1f}")
                        print(f"Running Avg (100): {avg_reward:.2f}")

                        if avg_reward >= 200:
                            print(f"SOLVED! Average reward {avg_reward:.2f} >= 200")
                        print(f"{'='*70}")

        return True


def train_lunarlander_ppo():
    """Train LunarLander using PPO"""

    print(f"{'='*70}")
    print(f"PPO Training on LunarLander-v2")
    print(f"Goal: Achieve scores > 200")
    print(f"{'='*70}\n")

    env = gym.make("LunarLander-v3")

    # PPO with optimized hyperparameters for LunarLander
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        verbose=1,
        device='cpu'
    )

    print(f"Model created successfully!")
    print(f"Algorithm: PPO")
    print(f"Learning rate: 3e-4")
    print(f"{'='*70}\n")

    callback = ProgressCallback(check_freq=1000)

    print("Starting training...")
    print("Target: Average reward > 200 over 100 episodes\n")

    total_timesteps = 500000

    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        progress_bar=False
    )

    save_dir = "models/LunarLander-v2-PPO"
    os.makedirs(save_dir, exist_ok=True)
    model.save(f"{save_dir}/ppo_lunarlander")

    print(f"\n{'='*70}")
    print(f"Training completed!")
    print(f"Total episodes: {len(callback.episode_rewards)}")

    if len(callback.episode_rewards) >= 100:
        final_avg = np.mean(callback.episode_rewards[-100:])
        best_avg = max([np.mean(callback.episode_rewards[max(0, i-99):i+1])
                       for i in range(99, len(callback.episode_rewards))])
        print(f"Final 100-episode average: {final_avg:.2f}")
        print(f"Best 100-episode average: {best_avg:.2f}")

        # Save training data
        training_data = {
            'algorithm': 'PPO',
            'episode_rewards': callback.episode_rewards,
            'timesteps': callback.timesteps,
            'final_avg': float(final_avg),
            'best_avg': float(best_avg)
        }

        with open(f"{save_dir}/training_data.json", 'w') as f:
            json.dump(training_data, f, indent=2)

    print(f"Model saved to: {save_dir}/ppo_lunarlander.zip")
    print(f"{'='*70}\n")

    # Plot training curve
    if len(callback.episode_rewards) > 0:
        plot_training_curve(callback.episode_rewards, callback.timesteps, save_dir)

    env.close()
    return model, callback.episode_rewards


def plot_training_curve(episode_rewards, timesteps, save_dir):
    """Plot LunarLander training curve"""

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

    plt.axhline(y=200, color='green', linestyle='--', linewidth=2, label='Success (200)')
    plt.axhline(y=0, color='gray', linestyle='-', linewidth=1, alpha=0.5)

    plt.xlabel('Timesteps')
    plt.ylabel('Reward')
    plt.title('LunarLander-v2 Training with PPO')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(f"{save_dir}/training_curve.png", dpi=150)
    plt.close()

    print(f"Training curve saved to: {save_dir}/training_curve.png")


if __name__ == "__main__":
    import torch

    print(f"\n{'='*70}")
    print("LUNARLANDER PPO TRAINING")
    print(f"{'='*70}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*70}\n")

    model, rewards = train_lunarlander_ppo()

    print(f"\n{'='*70}")
    print("TRAINING COMPLETE!")
    print(f"{'='*70}\n")
