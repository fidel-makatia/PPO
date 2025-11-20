"""
Train PPO on Atari Games using CNN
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
from PIL import Image


def preprocess_atari_frame(frame):
    """Preprocess Atari frame: grayscale, resize, normalize"""
    # Convert to grayscale
    if len(frame.shape) == 3:
        gray = np.dot(frame[..., :3], [0.299, 0.587, 0.114])
    else:
        gray = frame

    # Resize to 84x84
    img = Image.fromarray(gray.astype(np.uint8))
    img = img.resize((84, 84), Image.Resampling.BILINEAR)
    processed = np.array(img, dtype=np.float32)

    # Normalize
    processed = processed / 255.0

    return processed


def train_atari_ppo(env_name, max_episodes=2000, max_timesteps=10000,
                    update_timestep=4000, save_interval=200, log_interval=20,
                    hidden_dim=512):
    """
    Train PPO on Atari game with CNN

    Args:
        env_name: Atari environment name (e.g., "ALE/Breakout-v5")
        max_episodes: Maximum training episodes
        max_timesteps: Maximum timesteps per episode
        update_timestep: Update policy every n timesteps
        save_interval: Save model every n episodes
        log_interval: Print stats every n episodes
        hidden_dim: Hidden layer dimension
    """

    print(f"{'='*70}")
    print(f"Training PPO on {env_name}")
    print(f"{'='*70}")

    # Create environment with proper wrappers
    env = gym.make(env_name, render_mode=None, frameskip=1)

    # CNN input: 4 stacked frames
    state_shape = (4, 84, 84)
    action_dim = env.action_space.n

    # Initialize agent with CNN
    agent = AdvancedPPOAgent(
        state_shape=state_shape,
        action_dim=action_dim,
        lr_actor=2.5e-4,
        lr_critic=2.5e-4,
        gamma=0.99,
        gae_lambda=0.95,
        eps_clip=0.1,
        K_epochs=4,
        hidden_dim=hidden_dim,
        use_cnn=True,
        max_grad_norm=0.5,
        vf_coef=0.5,
        entropy_coef=0.01,
        target_kl=0.01,
        normalize_advantage=True,
        normalize_rewards=True,
        clip_value_loss=True
    )

    print(f"State shape: {state_shape}")
    print(f"Action dimension: {action_dim}")
    print(f"Device: {agent.device}")
    print(f"Using CNN: True")
    print(f"{'='*70}\n")

    # Training variables
    time_step = 0
    episode_rewards = []
    episode_lengths = []
    running_reward = 0
    best_reward = -float('inf')

    # For moving average
    reward_window = deque(maxlen=100)

    # Training statistics
    stats = {
        'episodes': [],
        'rewards': [],
        'lengths': [],
        'policy_losses': [],
        'value_losses': [],
        'entropies': [],
        'kl_divs': [],
        'learning_rates': []
    }

    # Create checkpoint directory
    checkpoint_dir = f"models/{env_name.replace('/', '_')}"
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Frame stacking
    frame_stack = deque(maxlen=4)

    # Training loop
    for episode in tqdm(range(1, max_episodes + 1), desc="Training"):
        state, info = env.reset()

        # Preprocess and stack frames
        state = preprocess_atari_frame(state)
        frame_stack.clear()
        for _ in range(4):
            frame_stack.append(state)
        state = np.stack(frame_stack, axis=0)

        episode_reward = 0
        episode_length = 0
        lives = info.get('lives', 0)

        for t in range(max_timesteps):
            time_step += 1
            episode_length += 1

            # Select action
            action = agent.select_action(state)

            # Take action in environment
            next_state, reward, terminated, truncated, info = env.step(action)

            # Preprocess and add to frame stack
            next_state_processed = preprocess_atari_frame(next_state)
            frame_stack.append(next_state_processed)
            next_state = np.stack(frame_stack, axis=0)

            # Clip reward for Atari
            reward = np.clip(reward, -1, 1)

            done = terminated or truncated

            # Check if life was lost (treat as done for training)
            current_lives = info.get('lives', 0)
            if lives > current_lives:
                done_signal = True
                lives = current_lives
            else:
                done_signal = done

            # Store reward and done flag
            agent.buffer.rewards.append(reward)
            agent.buffer.is_terminals.append(done_signal)

            episode_reward += reward
            state = next_state

            # Update PPO agent
            if time_step % update_timestep == 0:
                update_stats = agent.update()
                stats['policy_losses'].append(update_stats['policy_loss'])
                stats['value_losses'].append(update_stats['value_loss'])
                stats['entropies'].append(update_stats['entropy'])
                stats['kl_divs'].append(update_stats['kl_div'])
                stats['learning_rates'].append(update_stats['learning_rate'])

            if done:
                break

        # Store episode statistics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)
        reward_window.append(episode_reward)

        # Add to reward history for normalization
        agent.reward_history.append(episode_reward)

        running_reward = np.mean(reward_window)

        # Logging
        if episode % log_interval == 0:
            avg_reward = np.mean(episode_rewards[-log_interval:])
            avg_length = np.mean(episode_lengths[-log_interval:])

            print(f"\n{'='*70}")
            print(f"Episode {episode:4d} | Steps: {time_step}")
            print(f"Avg Reward: {avg_reward:8.2f} | Running Reward: {running_reward:8.2f}")
            print(f"Avg Length: {avg_length:8.1f}")
            if len(stats['policy_losses']) > 0:
                print(f"Policy Loss: {stats['policy_losses'][-1]:.4f} | "
                      f"Value Loss: {stats['value_losses'][-1]:.4f} | "
                      f"Entropy: {stats['entropies'][-1]:.4f}")
                print(f"KL Div: {stats['kl_divs'][-1]:.6f} | "
                      f"LR: {stats['learning_rates'][-1]:.6f}")
            print(f"{'='*70}")

        # Store statistics
        if episode % 10 == 0:
            stats['episodes'].append(episode)
            stats['rewards'].append(running_reward)
            stats['lengths'].append(np.mean(episode_lengths[-10:]))

        # Save best model
        if running_reward > best_reward:
            best_reward = running_reward
            agent.save(f"{checkpoint_dir}/best_model.pth")

        # Save periodic checkpoint
        if episode % save_interval == 0:
            agent.save(f"{checkpoint_dir}/episode_{episode}.pth")

    # Save final model
    agent.save(f"{checkpoint_dir}/final_model.pth")

    # Save statistics
    with open(f"{checkpoint_dir}/training_stats.json", 'w') as f:
        json.dump(stats, f, indent=2)

    # Plot training curves
    plot_atari_training_curves(stats, checkpoint_dir, env_name)

    print(f"\n{'='*70}")
    print(f"Training completed for {env_name}")
    print(f"Best running reward: {best_reward:.2f}")
    print(f"Model saved to: {checkpoint_dir}")
    print(f"{'='*70}\n")

    env.close()
    return agent, episode_rewards


def plot_atari_training_curves(stats, save_dir, env_name):
    """Plot comprehensive training curves for Atari"""

    fig = plt.figure(figsize=(16, 10))

    # 1. Rewards
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(stats['episodes'], stats['rewards'], linewidth=2, color='blue')
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Running Reward')
    ax1.set_title('Reward Progress')
    ax1.grid(True, alpha=0.3)

    # 2. Episode lengths
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(stats['episodes'], stats['lengths'], linewidth=2, color='orange')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Avg Episode Length')
    ax2.set_title('Episode Length')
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

    # 5. Entropy and KL
    ax5 = plt.subplot(2, 3, 5)
    if len(stats['entropies']) > 0:
        ax5_twin = ax5.twinx()
        line1 = ax5.plot(stats['entropies'], linewidth=1, alpha=0.7,
                        color='cyan', label='Entropy')
        line2 = ax5_twin.plot(stats['kl_divs'], linewidth=1, alpha=0.7,
                             color='magenta', label='KL Divergence')
        ax5.set_xlabel('Update')
        ax5.set_ylabel('Entropy', color='cyan')
        ax5_twin.set_ylabel('KL Divergence', color='magenta')
        ax5.set_title('Entropy and KL Divergence')
        ax5.grid(True, alpha=0.3)

        lines = line1 + line2
        labels = [l.get_label() for l in lines]
        ax5.legend(lines, labels, loc='upper right')

    # 6. Learning rate
    ax6 = plt.subplot(2, 3, 6)
    if len(stats['learning_rates']) > 0:
        ax6.plot(stats['learning_rates'], linewidth=1, alpha=0.7, color='green')
        ax6.set_xlabel('Update')
        ax6.set_ylabel('Learning Rate')
        ax6.set_title('Learning Rate Schedule')
        ax6.grid(True, alpha=0.3)

    plt.suptitle(f'Training Curves - {env_name}', fontsize=16, weight='bold')
    plt.tight_layout()
    plt.savefig(f"{save_dir}/training_curves.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    print("\n" + "="*70)
    print("ATARI PPO TRAINING CONFIGURATION")
    print("="*70)
    print(f"CUDA Available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"CUDA Version: {torch.version.cuda}")
        print("GPU training enabled")
    else:
        print("WARNING: CUDA not available! Training will be slow on CPU.")
    print("="*70 + "\n")

    # List of Atari games to train
    atari_games = [
        "ALE/Breakout-v5",
        "ALE/Pong-v5",
        "ALE/SpaceInvaders-v5"
    ]

    for game in atari_games:
        print(f"\n>>> Training on {game}...")
        agent, rewards = train_atari_ppo(
            env_name=game,
            max_episodes=1000,
            max_timesteps=10000,
            update_timestep=4000,
            save_interval=200,
            log_interval=20,
            hidden_dim=512
        )

    print("\n" + "="*70)
    print("ALL ATARI TRAINING COMPLETED!")
    print("="*70)
    print("Models and statistics saved in ./models directory")
    print("Training curves saved as PNG files")
    print("="*70 + "\n")
