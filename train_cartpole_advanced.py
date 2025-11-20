"""
Advanced CartPole training with better hyperparameters to achieve high scores
"""
import gymnasium as gym
import numpy as np
import torch
from advanced_ppo_agent import AdvancedPPOAgent
from tqdm import tqdm
import matplotlib.pyplot as plt
import os
import json
from collections import deque


def train_cartpole_advanced():
    """Train CartPole with advanced PPO to achieve scores near 500"""

    print(f"{'='*70}")
    print(f"Advanced PPO Training on CartPole-v1")
    print(f"Goal: Achieve consistent scores > 450")
    print(f"{'='*70}")

    env = gym.make("CartPole-v1")

    # Use advanced PPO agent with optimized hyperparameters
    agent = AdvancedPPOAgent(
        state_shape=env.observation_space.shape,
        action_dim=env.action_space.n,
        lr_actor=3e-4,
        lr_critic=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
        eps_clip=0.2,
        K_epochs=10,
        hidden_dim=256,  # Larger network
        use_cnn=False,
        max_grad_norm=0.5,
        vf_coef=0.5,
        entropy_coef=0.01,
        target_kl=0.015,
        normalize_advantage=True,
        normalize_rewards=False,  # CartPole rewards are already good
        clip_value_loss=True
    )

    print(f"State shape: {env.observation_space.shape}")
    print(f"Action dimension: {env.action_space.n}")
    print(f"Device: {agent.device}")
    print(f"Hidden dimension: 256")
    print(f"{'='*70}\n")

    # Training configuration
    max_episodes = 3000
    max_timesteps = 500
    update_timestep = 2000
    save_interval = 500
    log_interval = 50

    # Success criteria
    success_threshold = 450  # Consider solved if avg > 450
    success_window = 100  # Over last 100 episodes

    # Training variables
    time_step = 0
    episode_rewards = []
    episode_lengths = []
    best_avg_reward = 0

    reward_window = deque(maxlen=success_window)

    # Training statistics
    stats = {
        'episodes': [],
        'rewards': [],
        'lengths': [],
        'policy_losses': [],
        'value_losses': [],
        'entropies': [],
        'kl_divs': []
    }

    checkpoint_dir = "models/CartPole-v1"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Training loop
    print("Starting training...")
    print(f"Target: Average reward > {success_threshold} over {success_window} episodes\n")

    for episode in tqdm(range(1, max_episodes + 1), desc="Training"):
        state, _ = env.reset()
        episode_reward = 0
        episode_length = 0

        for t in range(max_timesteps):
            time_step += 1
            episode_length += 1

            # Select action
            action = agent.select_action(state)

            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Store reward and done
            agent.buffer.rewards.append(reward)
            agent.buffer.is_terminals.append(done)

            episode_reward += reward
            state = next_state

            # Update PPO agent
            if time_step % update_timestep == 0:
                update_stats = agent.update()
                stats['policy_losses'].append(update_stats['policy_loss'])
                stats['value_losses'].append(update_stats['value_loss'])
                stats['entropies'].append(update_stats['entropy'])
                stats['kl_divs'].append(update_stats['kl_div'])

            if done:
                break

        # Store episode statistics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        reward_window.append(episode_reward)
        agent.reward_history.append(episode_reward)

        running_avg = np.mean(reward_window)

        # Logging
        if episode % log_interval == 0:
            avg_reward = np.mean(episode_rewards[-log_interval:])
            avg_length = np.mean(episode_lengths[-log_interval:])

            print(f"\n{'='*70}")
            print(f"Episode {episode:4d} | Steps: {time_step}")
            print(f"Avg Reward (last {log_interval}): {avg_reward:8.2f}")
            print(f"Running Avg ({success_window}): {running_avg:8.2f}")
            print(f"Avg Length: {avg_length:8.1f}")

            if len(stats['policy_losses']) > 0:
                print(f"Policy Loss: {stats['policy_losses'][-1]:.4f} | "
                      f"Value Loss: {stats['value_losses'][-1]:.4f}")

            # Check if solved
            if running_avg >= success_threshold:
                print(f"✅ SOLVED! Average reward {running_avg:.2f} > {success_threshold}")

            print(f"{'='*70}")

        # Store statistics
        if episode % 10 == 0:
            stats['episodes'].append(episode)
            stats['rewards'].append(running_avg)
            stats['lengths'].append(np.mean(episode_lengths[-10:]))

        # Save best model
        if running_avg > best_avg_reward:
            best_avg_reward = running_avg
            agent.save(f"{checkpoint_dir}/best_model.pth")

            # Early stopping if solved
            if running_avg >= success_threshold and episode >= success_window:
                print(f"\n{'='*70}")
                print(f"🎉 CARTPOLE SOLVED!")
                print(f"Episode: {episode}")
                print(f"Average Reward: {running_avg:.2f}")
                print(f"Saving model and stopping training...")
                print(f"{'='*70}\n")
                break

        # Periodic checkpoint
        if episode % save_interval == 0:
            agent.save(f"{checkpoint_dir}/episode_{episode}.pth")

    # Save final model
    agent.save(f"{checkpoint_dir}/final_model.pth")

    # Save statistics
    with open(f"{checkpoint_dir}/training_stats_advanced.json", 'w') as f:
        json.dump(stats, f, indent=2)

    # Plot training curves
    plot_cartpole_curves(stats, checkpoint_dir)

    print(f"\n{'='*70}")
    print(f"Training completed!")
    print(f"Best average reward: {best_avg_reward:.2f}")
    print(f"Final running average: {running_avg:.2f}")
    print(f"Model saved to: {checkpoint_dir}")
    print(f"{'='*70}\n")

    env.close()
    return agent, episode_rewards


def plot_cartpole_curves(stats, save_dir):
    """Plot CartPole training curves"""

    fig = plt.figure(figsize=(16, 10))

    # 1. Rewards
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(stats['episodes'], stats['rewards'], linewidth=2, color='blue')
    ax1.axhline(y=450, color='green', linestyle='--', linewidth=2, label='Success Threshold')
    ax1.axhline(y=500, color='red', linestyle='--', linewidth=2, label='Max Score')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Running Average Reward')
    ax1.set_title('Reward Progress')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Episode lengths
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(stats['episodes'], stats['lengths'], linewidth=2, color='orange')
    ax2.axhline(y=500, color='red', linestyle='--', linewidth=2, label='Max Length')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Avg Episode Length')
    ax2.set_title('Episode Length')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. Policy loss
    ax3 = plt.subplot(2, 3, 3)
    if len(stats['policy_losses']) > 0:
        ax3.plot(stats['policy_losses'], linewidth=1, alpha=0.7, color='red')
        ax3.set_xlabel('Update')
        ax3.set_ylabel('Policy Loss')
        ax3.set_title('Policy Loss')
        ax3.grid(True, alpha=0.3)

    # 4. Value loss
    ax4 = plt.subplot(2, 3, 4)
    if len(stats['value_losses']) > 0:
        ax4.plot(stats['value_losses'], linewidth=1, alpha=0.7, color='purple')
        ax4.set_xlabel('Update')
        ax4.set_ylabel('Value Loss')
        ax4.set_title('Value Loss')
        ax4.grid(True, alpha=0.3)

    # 5. Entropy
    ax5 = plt.subplot(2, 3, 5)
    if len(stats['entropies']) > 0:
        ax5.plot(stats['entropies'], linewidth=1, alpha=0.7, color='cyan')
        ax5.set_xlabel('Update')
        ax5.set_ylabel('Entropy')
        ax5.set_title('Policy Entropy')
        ax5.grid(True, alpha=0.3)

    # 6. KL Divergence
    ax6 = plt.subplot(2, 3, 6)
    if len(stats['kl_divs']) > 0:
        ax6.plot(stats['kl_divs'], linewidth=1, alpha=0.7, color='magenta')
        ax6.axhline(y=0.015, color='red', linestyle='--', linewidth=1, label='Target KL')
        ax6.set_xlabel('Update')
        ax6.set_ylabel('KL Divergence')
        ax6.set_title('KL Divergence')
        ax6.legend()
        ax6.grid(True, alpha=0.3)

    plt.suptitle('CartPole-v1 Advanced PPO Training', fontsize=16, weight='bold')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/training_curves_advanced.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    print("\n" + "="*70)
    print("CARTPOLE ADVANCED TRAINING")
    print("="*70)
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("="*70 + "\n")

    agent, rewards = train_cartpole_advanced()

    print("\n" + "="*70)
    print("TRAINING COMPLETE!")
    print("="*70)
    print(f"Final statistics:")
    print(f"  - Total episodes: {len(rewards)}")
    print(f"  - Best 100-episode average: {max(np.convolve(rewards, np.ones(100)/100, mode='valid')):.2f}")
    print(f"  - Model saved to: models/CartPole-v1/best_model.pth")
    print("="*70 + "\n")
