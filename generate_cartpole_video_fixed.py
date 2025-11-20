"""
Generate CartPole video with proper rendering
"""
import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import cv2
import os

def generate_video():
    print("Loading trained PPO model...")
    model = PPO.load("models/CartPole-v1-SB3/ppo_cartpole")

    # Create environment with rgb_array rendering
    env = gym.make("CartPole-v1", render_mode="rgb_array")

    print("Generating video...")
    frames = []
    num_episodes = 3

    for episode in range(num_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False
        step = 0

        print(f"\nEpisode {episode + 1}:")

        while not done and step < 500:
            # Get action from trained model
            action, _ = model.predict(obs, deterministic=True)

            # Take action in environment
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            step += 1

            # Render and capture frame
            frame = env.render()

            # Add text overlay with episode info
            frame = frame.copy()
            text = f"Episode {episode+1} | Step {step} | Reward {episode_reward:.0f}"
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                       0.7, (0, 0, 0), 1, cv2.LINE_AA)

            frames.append(frame)

            if done:
                print(f"  Finished after {step} steps with reward {episode_reward:.0f}")
                # Hold final frame for 1 second
                for _ in range(30):
                    frames.append(frame)

    env.close()

    # Save video
    print("\nSaving video...")
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/ppo_cartpole_demo.mp4"

    if len(frames) > 0:
        height, width = frames[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, 30.0, (width, height))

        for frame in frames:
            # Convert RGB to BGR for cv2
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            out.write(frame_bgr)

        out.release()
        print(f"Video saved to: {output_path}")
        print(f"Total frames: {len(frames)}")
        print(f"Duration: {len(frames)/30:.1f} seconds")
    else:
        print("No frames captured!")

if __name__ == "__main__":
    generate_video()
