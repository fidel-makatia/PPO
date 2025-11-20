"""
CartPole training using Stable-Baselines3 PPO (professional implementation)
Perfect for PPO presentations - well-documented and proven algorithm
"""
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
import os
import matplotlib.pyplot as plt
from collections import deque


class ProgressCallback(BaseCallback):
    """Callback for logging training progress"""

    def __init__(self, check_freq=1000, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.episode_rewards = []
        self.episode_lengths = []
        self.current_rewards = []
        self.reward_window = deque(maxlen=100)

    def _on_step(self):
        # Log episode rewards
        if len(self.locals['infos']) > 0:
            for info in self.locals['infos']:
                if 'episode' in info:
                    episode_reward = info['episode']['r']
                    episode_length = info['episode']['l']
                    self.episode_rewards.append(episode_reward)
                    self.episode_lengths.append(episode_length)
                    self.reward_window.append(episode_reward)

                    if len(self.episode_rewards) % 50 == 0:
                        avg_reward = np.mean(list(self.reward_window))
                        print(f"\n{'='*70}")
                        print(f"Episode {len(self.episode_rewards):4d} | Timestep: {self.num_timesteps}")
                        print(f"Episode Reward: {episode_reward:.1f}")
                        print(f"Running Avg (100): {avg_reward:.2f}")

                        if avg_reward >= 475:
                            print(f"SOLVED! Average reward {avg_reward:.2f} >= 475")
                        print(f"{'='*70}")

        return True


def train_cartpole_sb3():
    """Train CartPole using Stable-Baselines3 PPO"""

    print(f"{'='*70}")
    print(f"Stable-Baselines3 PPO Training on CartPole-v1")
    print(f"Goal: Achieve scores > 475")
    print(f"{'='*70}\n")

    # Create environment
    env = gym.make("CartPole-v1")

    # Create PPO model with optimized hyperparameters for CartPole
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,        # Number of steps to run for each environment per update
        batch_size=64,       # Minibatch size
        n_epochs=10,         # Number of epoch when optimizing the surrogate loss
        gamma=0.99,          # Discount factor
        gae_lambda=0.95,     # Factor for trade-off of bias vs variance for GAE
        clip_range=0.2,      # Clipping parameter
        ent_coef=0.01,       # Entropy coefficient for the loss calculation
        vf_coef=0.5,         # Value function coefficient for the loss calculation
        max_grad_norm=0.5,   # Maximum value for gradient clipping
        verbose=1,
        device='cuda'        # Use GPU for faster training
    )

    print(f"Model created successfully!")
    print(f"Policy: MLP (Multi-Layer Perceptron)")
    print(f"Device: {model.device}")
    print(f"Learning rate: 3e-4")
    print(f"n_steps: 2048")
    print(f"batch_size: 64")
    print(f"n_epochs: 10")
    print(f"{'='*70}\n")

    # Create callback
    callback = ProgressCallback(check_freq=1000)

    # Train the model
    print("Starting training...")
    print("Target: Average reward > 475 over 100 episodes\n")

    total_timesteps = 100000  # Should solve CartPole in way less than this

    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        progress_bar=False
    )

    # Save the model
    save_dir = "models/CartPole-v1-SB3"
    os.makedirs(save_dir, exist_ok=True)
    model.save(f"{save_dir}/ppo_cartpole")

    print(f"\n{'='*70}")
    print(f"Training completed!")
    print(f"Total episodes: {len(callback.episode_rewards)}")

    if len(callback.episode_rewards) >= 100:
        final_avg = np.mean(callback.episode_rewards[-100:])
        best_avg = max([np.mean(callback.episode_rewards[max(0, i-99):i+1])
                       for i in range(99, len(callback.episode_rewards))])
        print(f"Final 100-episode average: {final_avg:.2f}")
        print(f"Best 100-episode average: {best_avg:.2f}")

    print(f"Model saved to: {save_dir}/ppo_cartpole.zip")
    print(f"{'='*70}\n")

    # Save training data for comparison
    import json
    if len(callback.episode_rewards) >= 100:
        # Create timesteps list (approximate based on episode indices)
        timesteps_list = []
        total_ts = 0
        for i, reward in enumerate(callback.episode_rewards):
            total_ts += int(reward)  # Approximate: episode length ~ reward for CartPole
            timesteps_list.append(total_ts)

        training_data = {
            'algorithm': 'PPO',
            'episode_rewards': callback.episode_rewards,
            'timesteps': timesteps_list,
            'final_avg': float(final_avg),
            'best_avg': float(best_avg)
        }

        with open(f"{save_dir}/training_data.json", 'w') as f:
            json.dump(training_data, f, indent=2)

    # Plot training curves
    if len(callback.episode_rewards) > 0:
        plot_training_curves(callback.episode_rewards, save_dir)

    env.close()
    return model, callback.episode_rewards


def plot_training_curves(episode_rewards, save_dir):
    """Plot CartPole training curves"""

    plt.figure(figsize=(12, 6))

    # Plot individual episode rewards
    plt.plot(episode_rewards, alpha=0.3, label='Episode Reward')

    # Plot running average
    if len(episode_rewards) >= 100:
        running_avgs = []
        for i in range(len(episode_rewards)):
            start_idx = max(0, i - 99)
            running_avgs.append(np.mean(episode_rewards[start_idx:i+1]))
        plt.plot(running_avgs, linewidth=2, label='Running Avg (100)', color='red')

    # Add threshold lines
    plt.axhline(y=475, color='green', linestyle='--', linewidth=2, label='Success Threshold')
    plt.axhline(y=500, color='blue', linestyle='--', linewidth=2, alpha=0.5, label='Max Score')

    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('CartPole-v1 Training with Stable-Baselines3 PPO')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig(f"{save_dir}/training_curve.png", dpi=150)
    plt.close()

    print(f"Training curve saved to: {save_dir}/training_curve.png")


def evaluate_model(model_path="models/CartPole-v1-SB3/ppo_cartpole.zip", n_episodes=10):
    """Evaluate the trained model"""

    print(f"\n{'='*70}")
    print(f"Evaluating trained PPO model")
    print(f"{'='*70}\n")

    # Load model
    model = PPO.load(model_path)

    # Create environment
    env = gym.make("CartPole-v1")

    episode_rewards = []

    for episode in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated

        episode_rewards.append(episode_reward)
        print(f"Episode {episode+1}: Reward = {episode_reward}")

    print(f"\n{'='*70}")
    print(f"Evaluation Results:")
    print(f"Average reward: {np.mean(episode_rewards):.2f}")
    print(f"Min reward: {np.min(episode_rewards):.2f}")
    print(f"Max reward: {np.max(episode_rewards):.2f}")
    print(f"{'='*70}\n")

    env.close()
    return episode_rewards


if __name__ == "__main__":
    import torch

    print(f"\n{'='*70}")
    print("CARTPOLE TRAINING WITH STABLE-BASELINES3 PPO")
    print(f"{'='*70}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*70}\n")

    # Train model
    model, rewards = train_cartpole_sb3()

    # Evaluate model
    print("\nEvaluating trained model...")
    eval_rewards = evaluate_model()

    print(f"\n{'='*70}")
    print("ALL DONE!")
    print(f"{'='*70}")
    print("Training completed successfully!")
    print(f"Model saved and ready for your PPO presentation.")
    print(f"{'='*70}\n")
