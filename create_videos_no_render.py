"""
Generate videos using matplotlib visualization (no pygame needed)
"""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import imageio
import gymnasium as gym
from ppo_agent import PPOAgent
from advanced_ppo_agent import AdvancedPPOAgent
import os


def visualize_cartpole_state(state, step, episode, score):
    """Create a matplotlib visualization of CartPole state"""
    fig, ax = plt.subplots(figsize=(10, 6), dpi=100)

    cart_pos, cart_vel, pole_angle, pole_vel = state

    # Draw track
    track_y = 0
    track_length = 4.8
    ax.plot([-track_length/2, track_length/2], [track_y, track_y], 'k-', linewidth=3)

    # Draw cart
    cart_width = 0.4
    cart_height = 0.2
    cart = patches.Rectangle((cart_pos - cart_width/2, track_y), cart_width, cart_height,
                             linewidth=2, edgecolor='blue', facecolor='lightblue')
    ax.add_patch(cart)

    # Draw pole
    pole_length = 1.0
    pole_x = cart_pos + pole_length * np.sin(pole_angle)
    pole_y = track_y + cart_height + pole_length * np.cos(pole_angle)
    ax.plot([cart_pos, pole_x], [track_y + cart_height, pole_y], 'r-', linewidth=4)

    # Draw pole tip
    ax.plot(pole_x, pole_y, 'ro', markersize=10)

    # Set limits and labels
    ax.set_xlim(-3, 3)
    ax.set_ylim(-0.5, 2.5)
    ax.set_aspect('equal')
    ax.axis('off')

    # Title and info
    ax.text(0, 2.3, f'CartPole-v1 - PPO Agent', ha='center', fontsize=18, weight='bold')
    info_text = f'Episode: {episode} | Step: {step} | Score: {score:.0f}'
    ax.text(0, -0.3, info_text, ha='center', fontsize=14,
           bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.8))

    # Convert to image
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    frame = buf[:, :, :3]
    plt.close(fig)

    return frame


def visualize_acrobot_state(state, step, episode, score):
    """Create a matplotlib visualization of Acrobot state"""
    fig, ax = plt.subplots(figsize=(10, 10), dpi=100)

    # Acrobot state: [cos(theta1), sin(theta1), cos(theta2), sin(theta2), thetadot1, thetadot2]
    theta1 = np.arctan2(state[1], state[0])
    theta2 = np.arctan2(state[3], state[2])

    # Link lengths
    l1 = 1.0
    l2 = 1.0

    # Joint positions
    x0, y0 = 0, 0
    x1 = l1 * np.sin(theta1)
    y1 = -l1 * np.cos(theta1)
    x2 = x1 + l2 * np.sin(theta1 + theta2)
    y2 = y1 - l2 * np.cos(theta1 + theta2)

    # Draw links
    ax.plot([x0, x1], [y0, y1], 'b-', linewidth=8, solid_capstyle='round')
    ax.plot([x1, x2], [y1, y2], 'r-', linewidth=8, solid_capstyle='round')

    # Draw joints
    ax.plot(x0, y0, 'ko', markersize=15)
    ax.plot(x1, y1, 'go', markersize=12)
    ax.plot(x2, y2, 'ro', markersize=12)

    # Draw goal line
    ax.axhline(y=1, color='green', linestyle='--', linewidth=2, alpha=0.5, label='Goal')

    # Set limits
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(-2.5, 2.5)
    ax.set_aspect('equal')
    ax.axis('off')

    # Title and info
    ax.text(0, 2.3, f'Acrobot-v1 - PPO Agent', ha='center', fontsize=18, weight='bold')
    info_text = f'Episode: {episode} | Step: {step} | Score: {score:.0f}'
    ax.text(0, -2.3, info_text, ha='center', fontsize=14,
           bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.8))

    # Convert to image
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
    frame = buf[:, :, :3]
    plt.close(fig)

    return frame


def create_cartpole_video(model_path="models/CartPole-v1/best_model.pth",
                          save_path="results/cartpole_gameplay.mp4",
                          num_episodes=3, fps=30):
    """Generate MP4 video of CartPole gameplay"""

    print(f"\n{'='*70}")
    print(f"Generating CartPole-v1 MP4 Video")
    print(f"{'='*70}\n")

    env = gym.make("CartPole-v1")

    # Load agent
    agent = PPOAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        hidden_dim=128
    )

    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"Loaded model from {model_path}")
    else:
        print(f"Model not found at {model_path}")
        return

    all_frames = []
    episode_scores = []

    for episode in range(num_episodes):
        print(f"\nRecording Episode {episode + 1}/{num_episodes}")

        state, _ = env.reset()
        steps = 0
        episode_reward = 0
        done = False

        while not done and steps < 500:
            steps += 1

            # Create visualization frame
            frame = visualize_cartpole_state(state, steps, episode + 1, episode_reward)
            all_frames.append(frame)

            # Select action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(agent.device)
                action, _, _ = agent.policy_old.act(state_tensor)

            # Take action
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward

            if done:
                # Hold final frame for 1 second
                final_frame = visualize_cartpole_state(state, steps, episode + 1, episode_reward)
                for _ in range(fps):
                    all_frames.append(final_frame)
                break

        episode_scores.append(episode_reward)
        print(f"  Score: {episode_reward:.1f} | Steps: {steps}")

    env.close()

    # Save as MP4
    print(f"\nSaving MP4 to {save_path}...")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    imageio.mimsave(save_path, all_frames, fps=fps, codec='libx264', quality=8)

    print(f"\n{'='*70}")
    print(f"MP4 saved to: {save_path}")
    print(f"Total frames: {len(all_frames)}")
    print(f"Duration: {len(all_frames)/fps:.1f} seconds")
    print(f"Average score: {np.mean(episode_scores):.1f}")
    print(f"{'='*70}\n")


def create_acrobot_video(model_path="models/Acrobot-v1/best_model.pth",
                        save_path="results/acrobot_gameplay.mp4",
                        num_episodes=3, fps=30):
    """Generate MP4 video of Acrobot gameplay"""

    print(f"\n{'='*70}")
    print(f"Generating Acrobot-v1 MP4 Video")
    print(f"{'='*70}\n")

    env = gym.make("Acrobot-v1")

    # Load agent (Acrobot was trained with hidden_dim=1024)
    agent = AdvancedPPOAgent(
        state_shape=env.observation_space.shape,
        action_dim=env.action_space.n,
        hidden_dim=1024,
        use_cnn=False
    )

    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"Loaded model from {model_path}")
    else:
        print(f"Model not found at {model_path}")
        return

    all_frames = []
    episode_scores = []

    for episode in range(num_episodes):
        print(f"\nRecording Episode {episode + 1}/{num_episodes}")

        state, _ = env.reset()
        steps = 0
        episode_reward = 0
        done = False

        while not done and steps < 500:
            steps += 1

            # Create visualization frame
            frame = visualize_acrobot_state(state, steps, episode + 1, episode_reward)
            all_frames.append(frame)

            # Select action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(agent.device)
                action, _, _ = agent.policy_old.act(state_tensor)

            # Take action
            state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward

            if done:
                # Hold final frame for 1 second
                final_frame = visualize_acrobot_state(state, steps, episode + 1, episode_reward)
                for _ in range(fps):
                    all_frames.append(final_frame)
                break

        episode_scores.append(episode_reward)
        print(f"  Score: {episode_reward:.1f} | Steps: {steps}")

    env.close()

    # Save as MP4
    print(f"\nSaving MP4 to {save_path}...")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    imageio.mimsave(save_path, all_frames, fps=fps, codec='libx264', quality=8)

    print(f"\n{'='*70}")
    print(f"MP4 saved to: {save_path}")
    print(f"Total frames: {len(all_frames)}")
    print(f"Duration: {len(all_frames)/fps:.1f} seconds")
    print(f"Average score: {np.mean(episode_scores):.1f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    print("\n" + "="*70)
    print("GENERATING VIDEOS FOR CLASSIC CONTROL ENVIRONMENTS")
    print("="*70 + "\n")

    # CartPole
    if os.path.exists("models/CartPole-v1/best_model.pth"):
        create_cartpole_video()
    else:
        print("CartPole model not found\n")

    # Acrobot
    if os.path.exists("models/Acrobot-v1/best_model.pth"):
        create_acrobot_video()
    else:
        print("Acrobot model not found\n")

    print("\n" + "="*70)
    print("ALL VIDEOS GENERATED!")
    print("="*70)
    print("\nVideos saved to:")
    print("  - results/cartpole_gameplay.mp4")
    print("  - results/acrobot_gameplay.mp4")
    print("  - results/gridworld_gameplay.mp4 (already exists)")
    print("="*70 + "\n")
