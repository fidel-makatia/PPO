import gymnasium as gym
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from gridworld_env import GridWorldEnv
from ppo_agent import PPOAgent
import os


def test_policy(env_name, model_path, is_custom_env=False, num_episodes=5, render=True):
    """
    Test trained policy and visualize performance

    Args:
        env_name: Name of the environment
        model_path: Path to the trained model
        is_custom_env: Whether using custom gridworld
        num_episodes: Number of test episodes
        render: Whether to render the environment
    """

    print(f"\n{'='*60}")
    print(f"Testing Policy on {env_name}")
    print(f"Model: {model_path}")
    print(f"{'='*60}\n")

    # Create environment
    if is_custom_env:
        env = GridWorldEnv(size=5)
    else:
        env = gym.make(env_name, render_mode='rgb_array' if render else None)

    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Initialize agent and load model
    agent = PPOAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        hidden_dim=128
    )

    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"Loaded model from {model_path}")
    else:
        print(f"Model not found at {model_path}")
        return

    # Test the policy
    total_rewards = []
    episode_lengths = []

    for episode in range(num_episodes):
        state, _ = env.reset()
        episode_reward = 0
        steps = 0
        trajectory = []

        print(f"\nEpisode {episode + 1}/{num_episodes}")

        while True:
            steps += 1

            # Select action (deterministic for testing)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(agent.device)
                action_probs, _ = agent.policy.forward(state_tensor)
                action = torch.argmax(action_probs).item()

            trajectory.append((state.copy(), action))

            # Take action
            state, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            done = terminated or truncated

            if done:
                break

            if steps >= 500:  # Max steps
                break

        total_rewards.append(episode_reward)
        episode_lengths.append(steps)

        print(f"  Reward: {episode_reward:.2f} | Steps: {steps}")

        # Visualize GridWorld trajectory for first episode
        if is_custom_env and episode == 0 and render:
            visualize_gridworld_trajectory(env, trajectory, save_path=f"results/{env_name}_trajectory.png")

    env.close()

    # Print statistics
    print(f"\n{'='*60}")
    print(f"Test Results for {env_name}")
    print(f"{'='*60}")
    print(f"Average Reward: {np.mean(total_rewards):.2f} ± {np.std(total_rewards):.2f}")
    print(f"Average Steps: {np.mean(episode_lengths):.2f} ± {np.std(episode_lengths):.2f}")
    print(f"{'='*60}\n")

    return total_rewards, episode_lengths


def visualize_gridworld_trajectory(env, trajectory, save_path=None):
    """Visualize the agent's trajectory in GridWorld"""
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    action_names = ['Up', 'Down', 'Left', 'Right']

    # Show key steps in the trajectory
    num_plots = min(6, len(trajectory))
    step_indices = np.linspace(0, len(trajectory) - 1, num_plots, dtype=int)

    for idx, step_idx in enumerate(step_indices):
        state, action = trajectory[step_idx]

        # Draw grid
        for i in range(env.size + 1):
            axes[idx].axhline(i, color='black', linewidth=1)
            axes[idx].axvline(i, color='black', linewidth=1)

        # Draw holes
        for hole in env.holes:
            axes[idx].add_patch(Rectangle(hole, 1, 1, color='red', alpha=0.5))
            axes[idx].text(hole[0] + 0.5, hole[1] + 0.5, 'H',
                          ha='center', va='center', fontsize=20, color='white', weight='bold')

        # Draw goal
        axes[idx].add_patch(Rectangle(env.goal, 1, 1, color='green', alpha=0.5))
        axes[idx].text(env.goal[0] + 0.5, env.goal[1] + 0.5, 'G',
                      ha='center', va='center', fontsize=20, color='white', weight='bold')

        # Draw agent at current position
        agent_x, agent_y = state
        axes[idx].add_patch(Rectangle((agent_x, agent_y), 1, 1, color='blue', alpha=0.7))
        axes[idx].text(agent_x + 0.5, agent_y + 0.5, 'A',
                      ha='center', va='center', fontsize=20, color='white', weight='bold')

        axes[idx].set_xlim(0, env.size)
        axes[idx].set_ylim(0, env.size)
        axes[idx].set_aspect('equal')
        axes[idx].invert_yaxis()
        axes[idx].set_title(f'Step {step_idx + 1}: Action={action_names[action]}')

    plt.suptitle('Agent Trajectory in GridWorld', fontsize=16, weight='bold')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"Trajectory visualization saved to {save_path}")

    plt.close()


def visualize_cartpole(env_name, model_path, save_path=None):
    """Create a simple performance visualization for CartPole"""

    print(f"\n{'='*60}")
    print(f"Creating CartPole Performance Visualization")
    print(f"{'='*60}\n")

    # Run multiple episodes to collect statistics
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Initialize agent and load model
    agent = PPOAgent(state_dim=state_dim, action_dim=action_dim, hidden_dim=128)

    if os.path.exists(model_path):
        agent.load(model_path)
    else:
        print(f"Model not found at {model_path}")
        return

    # Run 20 episodes to get statistics
    episode_lengths = []
    for _ in range(20):
        state, _ = env.reset()
        steps = 0

        while steps < 500:
            steps += 1

            # Select action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(agent.device)
                action_probs, _ = agent.policy.forward(state_tensor)
                action = torch.argmax(action_probs).item()

            state, reward, terminated, truncated, _ = env.step(action)

            if terminated or truncated:
                break

        episode_lengths.append(steps)

    env.close()

    # Create visualization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Episode lengths over time
    ax1.plot(episode_lengths, marker='o', linestyle='-', linewidth=2)
    ax1.axhline(np.mean(episode_lengths), color='r', linestyle='--', label=f'Mean: {np.mean(episode_lengths):.1f}')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Episode Length (steps)')
    ax1.set_title('CartPole Performance Over 20 Episodes')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Histogram of episode lengths
    ax2.hist(episode_lengths, bins=10, edgecolor='black', alpha=0.7)
    ax2.axvline(np.mean(episode_lengths), color='r', linestyle='--', linewidth=2, label=f'Mean: {np.mean(episode_lengths):.1f}')
    ax2.set_xlabel('Episode Length (steps)')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Distribution of Episode Lengths')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f'CartPole Policy Performance\nAvg: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f} steps',
                 fontsize=14, weight='bold')
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150)
        print(f"CartPole visualization saved to {save_path}")

    plt.close()


if __name__ == "__main__":
    print("\n" + "="*60)
    print("PPO POLICY TESTING")
    print("="*60 + "\n")

    # Test GridWorld
    if os.path.exists("models/GridWorld/best_model.pth"):
        test_policy(
            env_name="GridWorld",
            model_path="models/GridWorld/best_model.pth",
            is_custom_env=True,
            num_episodes=5,
            render=True
        )
    else:
        print("GridWorld model not found. Train the model first using train.py")

    # Test CartPole
    if os.path.exists("models/CartPole-v1/best_model.pth"):
        test_policy(
            env_name="CartPole-v1",
            model_path="models/CartPole-v1/best_model.pth",
            is_custom_env=False,
            num_episodes=5,
            render=False
        )

        # Create visualization
        visualize_cartpole(
            env_name="CartPole-v1",
            model_path="models/CartPole-v1/best_model.pth",
            save_path="results/CartPole-v1_episode.png"
        )
    else:
        print("CartPole model not found. Train the model first using train.py")

    print("\n" + "="*60)
    print("TESTING COMPLETED!")
    print("="*60 + "\n")
