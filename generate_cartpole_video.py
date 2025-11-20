"""
Generate video of trained CartPole agent using Stable-Baselines3 PPO
Shows the agent achieving high scores (450-500)
"""
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from gymnasium.wrappers import RecordVideo
import os

def generate_cartpole_video():
    """Generate video of trained CartPole agent"""

    model_path = "models/CartPole-v1-SB3/ppo_cartpole.zip"
    video_dir = "videos/CartPole-v1-SB3"
    os.makedirs(video_dir, exist_ok=True)

    print(f"{'='*70}")
    print(f"Generating CartPole Video with Trained PPO Agent")
    print(f"{'='*70}\n")

    # Load the trained model
    print(f"Loading model from: {model_path}")
    model = PPO.load(model_path)
    print(f"Model loaded successfully!\n")

    # Create environment with video recording wrapper
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    env = RecordVideo(
        env,
        video_dir,
        episode_trigger=lambda x: True,  # Record all episodes
        name_prefix="cartpole_trained"
    )

    n_episodes = 5
    episode_rewards = []

    print(f"Running {n_episodes} episodes with video recording...")
    print(f"{'='*70}\n")

    for episode in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False
        steps = 0

        while not done:
            # Use deterministic actions for evaluation
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            steps += 1
            done = terminated or truncated

        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}: Reward = {episode_reward:.0f}, Steps = {steps}")

    env.close()

    print(f"\n{'='*70}")
    print(f"Video Recording Complete!")
    print(f"Average reward: {np.mean(episode_rewards):.2f}")
    print(f"Min reward: {np.min(episode_rewards):.0f}")
    print(f"Max reward: {np.max(episode_rewards):.0f}")
    print(f"Videos saved to: {video_dir}")
    print(f"{'='*70}\n")

    return episode_rewards, video_dir


if __name__ == "__main__":
    print(f"\n{'='*70}")
    print("CARTPOLE VIDEO GENERATION")
    print(f"{'='*70}\n")

    rewards, video_dir = generate_cartpole_video()

    print(f"\n{'='*70}")
    print("VIDEO GENERATION COMPLETE!")
    print(f"{'='*70}")
    print(f"The trained CartPole agent achieved:")
    print(f"  - Average score: {np.mean(rewards):.2f}")
    print(f"  - Scores: {[int(r) for r in rewards]}")
    print(f"  - Videos saved to: {video_dir}")
    print(f"\nThis video is perfect for your PPO presentation!")
    print(f"{'='*70}\n")
