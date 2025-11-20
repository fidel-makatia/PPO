import gymnasium as gym
import numpy as np
import torch
from ppo_agent import PPOAgent
from gridworld_env import GridWorldEnv
from tqdm import tqdm
import matplotlib.pyplot as plt
import os


def train_ppo(env_name, is_custom_env=False, max_episodes=1000, max_timesteps=500,
              update_timestep=2000, save_interval=100, log_interval=10):
    """
    Train PPO agent on the given environment

    Args:
        env_name: Name of the environment or 'GridWorld' for custom env
        is_custom_env: Whether using custom gridworld
        max_episodes: Maximum number of episodes to train
        max_timesteps: Maximum timesteps per episode
        update_timestep: Update policy every n timesteps
        save_interval: Save model every n episodes
        log_interval: Print stats every n episodes
    """

    print(f"{'='*60}")
    print(f"Training PPO on {env_name}")
    print(f"{'='*60}")

    # Create environment
    if is_custom_env:
        env = GridWorldEnv(size=5)
    else:
        env = gym.make(env_name)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Initialize agent
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        lr_actor=3e-4,
        lr_critic=1e-3,
        gamma=0.99,
        eps_clip=0.2,
        K_epochs=4,
        hidden_dim=128
    )

    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    print(f"Device: {agent.device}")
    print(f"{'='*60}\n")

    # Training variables
    time_step = 0
    episode_rewards = []
    running_reward = 0
    best_reward = -float('inf')

    # Create checkpoint directory
    checkpoint_dir = f"models/{env_name.replace('/', '_')}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Training loop
    for episode in tqdm(range(1, max_episodes + 1), desc="Training"):
        state, _ = env.reset()
        episode_reward = 0

        for t in range(max_timesteps):
            time_step += 1

            # Select action
            action = agent.select_action(state)

            # Take action in environment
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store reward and done flag
            agent.memory.rewards.append(reward)
            agent.memory.is_terminals.append(done)

            episode_reward += reward

            # Update PPO agent
            if time_step % update_timestep == 0:
                agent.update()

            if done:
                break

        episode_rewards.append(episode_reward)
        running_reward = 0.05 * episode_reward + (1 - 0.05) * running_reward

        # Logging
        if episode % log_interval == 0:
            avg_reward = np.mean(episode_rewards[-log_interval:])
            print(f"\nEpisode {episode:4d} | "
                  f"Avg Reward: {avg_reward:7.2f} | "
                  f"Running Reward: {running_reward:7.2f}")

        # Save best model
        if running_reward > best_reward:
            best_reward = running_reward
            agent.save(f"{checkpoint_dir}/best_model.pth")

        # Save periodic checkpoint
        if episode % save_interval == 0:
            agent.save(f"{checkpoint_dir}/episode_{episode}.pth")

    # Save final model
    agent.save(f"{checkpoint_dir}/final_model.pth")

    # Plot training curve
    plt.figure(figsize=(10, 5))
    plt.plot(episode_rewards, alpha=0.6, label='Episode Reward')

    # Compute moving average
    window_size = 50
    moving_avg = np.convolve(episode_rewards, np.ones(window_size)/window_size, mode='valid')
    plt.plot(range(window_size-1, len(episode_rewards)), moving_avg, label=f'Moving Avg ({window_size})', linewidth=2)

    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title(f'PPO Training on {env_name}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{checkpoint_dir}/training_curve.png", dpi=150)
    plt.close()

    print(f"\n{'='*60}")
    print(f"Training completed for {env_name}")
    print(f"Best running reward: {best_reward:.2f}")
    print(f"Model saved to: {checkpoint_dir}")
    print(f"{'='*60}\n")

    env.close()
    return agent, episode_rewards


if __name__ == "__main__":
    # Train on GridWorld (custom environment)
    print("\n" + "="*60)
    print("TRAINING CONFIGURATION")
    print("="*60)
    print("Using GPU with 96GB VRAM")
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("="*60 + "\n")

    # Train on custom GridWorld
    agent_gridworld, rewards_gridworld = train_ppo(
        env_name="GridWorld",
        is_custom_env=True,
        max_episodes=500,
        max_timesteps=100,
        update_timestep=1000,
        save_interval=50,
        log_interval=10
    )

    # Train on CartPole (classic environment)
    agent_cartpole, rewards_cartpole = train_ppo(
        env_name="CartPole-v1",
        is_custom_env=False,
        max_episodes=500,
        max_timesteps=500,
        update_timestep=2000,
        save_interval=50,
        log_interval=10
    )

    print("\n" + "="*60)
    print("ALL TRAINING COMPLETED!")
    print("="*60)
    print("Models saved in ./models directory")
    print("Training curves saved as PNG files")
    print("="*60 + "\n")
