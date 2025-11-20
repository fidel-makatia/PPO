"""
LunarLander-v2 training using Stable-Baselines3 A2C
For comparison with PPO
"""
import gymnasium as gym
import numpy as np
from stable_baselines3 import A2C
from stable_baselines3.common.callbacks import BaseCallback
import os
import matplotlib.pyplot as plt
from collections import deque
import json


class ProgressCallback(BaseCallback):
    def __init__(self, check_freq=1000, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.episode_rewards = []
        self.reward_window = deque(maxlen=100)
        self.timesteps = []

    def _on_step(self):
        if len(self.locals['infos']) > 0:
            for info in self.locals['infos']:
                if 'episode' in info:
                    episode_reward = info['episode']['r']
                    self.episode_rewards.append(episode_reward)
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


def train_lunarlander_a2c():
    print(f"{'='*70}")
    print(f"A2C Training on LunarLander-v2")
    print(f"{'='*70}\n")

    env = gym.make("LunarLander-v3")

    model = A2C(
        "MlpPolicy",
        env,
        learning_rate=7e-4,
        n_steps=5,
        gamma=0.99,
        gae_lambda=1.0,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        use_rms_prop=True,
        verbose=1,
        device='cpu'
    )

    print(f"Algorithm: A2C\n")

    callback = ProgressCallback()
    model.learn(total_timesteps=500000, callback=callback, progress_bar=False)

    save_dir = "models/LunarLander-v2-A2C"
    os.makedirs(save_dir, exist_ok=True)
    model.save(f"{save_dir}/a2c_lunarlander")

    if len(callback.episode_rewards) >= 100:
        final_avg = np.mean(callback.episode_rewards[-100:])
        best_avg = max([np.mean(callback.episode_rewards[max(0, i-99):i+1])
                       for i in range(99, len(callback.episode_rewards))])

        training_data = {
            'algorithm': 'A2C',
            'episode_rewards': callback.episode_rewards,
            'timesteps': callback.timesteps,
            'final_avg': float(final_avg),
            'best_avg': float(best_avg)
        }
        with open(f"{save_dir}/training_data.json", 'w') as f:
            json.dump(training_data, f, indent=2)

    env.close()
    print(f"\nA2C Training Complete!")
    return model


if __name__ == "__main__":
    train_lunarlander_a2c()
