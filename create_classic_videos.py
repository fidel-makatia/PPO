"""
Generate videos for CartPole, Acrobot, and other classic control environments
"""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import torch
import imageio
import gymnasium as gym
from ppo_agent import PPOAgent
from advanced_ppo_agent import AdvancedPPOAgent
import os


def create_cartpole_video(model_path="models/CartPole-v1/best_model.pth",
                          save_path="results/cartpole_gameplay.mp4",
                          num_episodes=3, fps=30):
    """Generate MP4 video of CartPole gameplay"""

    print(f"\n{'='*70}")
    print(f"Generating CartPole-v1 MP4 Video")
    print(f"{'='*70}\n")

    env = gym.make("CartPole-v1", render_mode='rgb_array')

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

            # Get rendered frame
            frame = env.render()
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
                for _ in range(fps):
                    all_frames.append(frame)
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

    env = gym.make("Acrobot-v1", render_mode='rgb_array')

    # Load agent - Acrobot uses AdvancedPPOAgent
    agent = AdvancedPPOAgent(
        state_shape=env.observation_space.shape,
        action_dim=env.action_space.n,
        hidden_dim=512,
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

            # Get rendered frame
            frame = env.render()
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
                for _ in range(fps):
                    all_frames.append(frame)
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
    print("GENERATING VIDEOS FOR ALL CLASSIC CONTROL ENVIRONMENTS")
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
