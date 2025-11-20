"""
CartPole training with SIMPLE PPO agent - proven to work
"""
import gymnasium as gym
import numpy as np
import torch
from ppo_agent import PPOAgent
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
from collections import deque


def train_cartpole_simple():
    """Train CartPole with simple, proven PPO implementation"""

    print(f"{'='*70}")
    print(f"Simple PPO Training on CartPole-v1")
    print(f"Goal: Achieve scores > 450")
    print(f"{'='*70}")

    env = gym.make("CartPole-v1")

    # Use simple PPO agent with proven hyperparameters
    agent = PPOAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        lr_actor=3e-4,
        lr_critic=1e-3,
        gamma=0.99,
        eps_clip=0.2,
        K_epochs=4,
        hidden_dim=128
    )

    print(f"State dim: {env.observation_space.shape[0]}")
    print(f"Action dim: {env.action_space.n}")
    print(f"Device: {agent.device}")
    print(f"Hidden dim: 128")
    print(f"{'='*70}\n")

    # Training configuration
    max_episodes = 1000
    max_timesteps = 500
    update_interval = 500  # Update every 500 timesteps (much more frequent!)

    # Success criteria
    success_threshold = 475  # Consider solved if avg > 475
    success_window = 100

    # Training variables
    timestep = 0
    episode_rewards = []
    reward_window = deque(maxlen=success_window)
    best_avg_reward = 0

    print("Starting training...")
    print(f"Target: Average reward > {success_threshold} over {success_window} episodes\n")

    for episode in tqdm(range(1, max_episodes + 1), desc="Training"):
        state, _ = env.reset()
        episode_reward = 0

        for t in range(max_timesteps):
            timestep += 1

            # Select action
            action = agent.select_action(state)

            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store reward and done flag
            agent.memory.rewards.append(reward)
            agent.memory.is_terminals.append(done)

            episode_reward += reward
            state = next_state

            # Update PPO agent
            if timestep % update_interval == 0:
                agent.update()

            if done:
                break

        # Store episode statistics
        episode_rewards.append(episode_reward)
        reward_window.append(episode_reward)

        running_avg = np.mean(reward_window)

        # Logging
        if episode % 50 == 0:
            avg_reward = np.mean(episode_rewards[-50:])
            print(f"\n{'='*70}")
            print(f"Episode {episode:4d} | Timesteps: {timestep}")
            print(f"Last 50 Avg: {avg_reward:8.2f}")
            print(f"Running Avg (100): {running_avg:8.2f}")
            print(f"Best Avg: {best_avg_reward:8.2f}")

            if running_avg >= success_threshold:
                print(f"✅ SOLVED! Average reward {running_avg:.2f} > {success_threshold}")
            print(f"{'='*70}")

        # Save best model
        if running_avg > best_avg_reward:
            best_avg_reward = running_avg
            os.makedirs("models/CartPole-v1-simple", exist_ok=True)
            agent.save("models/CartPole-v1-simple/best_model.pth")

        # Early stopping if solved
        if running_avg >= success_threshold and episode >= success_window:
            print(f"\n{'='*70}")
            print(f"🎉 CARTPOLE SOLVED!")
            print(f"Episode: {episode}")
            print(f"Average Reward: {running_avg:.2f}")
            print(f"{'='*70}\n")
            break

    # Save final model
    agent.save("models/CartPole-v1-simple/final_model.pth")

    # Plot training curve
    plt.figure(figsize=(10, 6))
    plt.plot(episode_rewards, alpha=0.3, label='Episode Reward')

    # Plot running average
    running_avgs = []
    for i in range(len(episode_rewards)):
        start_idx = max(0, i - success_window + 1)
        running_avgs.append(np.mean(episode_rewards[start_idx:i+1]))

    plt.plot(running_avgs, linewidth=2, label=f'Running Avg ({success_window})', color='red')
    plt.axhline(y=success_threshold, color='green', linestyle='--', linewidth=2, label='Success Threshold')
    plt.axhline(y=500, color='blue', linestyle='--', linewidth=2, alpha=0.5, label='Max Score')

    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('CartPole-v1 Simple PPO Training')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("models/CartPole-v1-simple/training_curve.png", dpi=150)
    plt.close()

    print(f"Training completed!")
    print(f"Best average reward: {best_avg_reward:.2f}")
    print(f"Final running average: {running_avg:.2f}")
    print(f"Total episodes: {episode}")
    print(f"Model saved to: models/CartPole-v1-simple/best_model.pth")

    env.close()
    return agent, episode_rewards


if __name__ == "__main__":
    print(f"\n{'='*70}")
    print("CARTPOLE SIMPLE PPO TRAINING")
    print(f"{'='*70}")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'='*70}\n")

    agent, rewards = train_cartpole_simple()

    print(f"\n{'='*70}")
    print("TRAINING COMPLETE!")
    print(f"{'='*70}")
    print(f"Final statistics:")
    print(f"  - Total episodes: {len(rewards)}")
    if len(rewards) >= 100:
        print(f"  - Best 100-episode average: {max(np.convolve(rewards, np.ones(100)/100, mode='valid')):.2f}")
    print(f"  - Model saved to: models/CartPole-v1-simple/best_model.pth")
    print(f"{'='*70}\n")
