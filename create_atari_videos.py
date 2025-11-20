"""
Generate MP4 videos of trained Atari agents
"""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import torch
import imageio
import gymnasium as gym
from advanced_ppo_agent import AdvancedPPOAgent
import os
from collections import deque
from PIL import Image


def preprocess_atari_frame(frame):
    """Preprocess Atari frame: grayscale, resize, normalize"""
    if len(frame.shape) == 3:
        gray = np.dot(frame[..., :3], [0.299, 0.587, 0.114])
    else:
        gray = frame

    img = Image.fromarray(gray.astype(np.uint8))
    img = img.resize((84, 84), Image.Resampling.BILINEAR)
    processed = np.array(img, dtype=np.float32) / 255.0

    return processed


def create_atari_mp4(env_name, model_path, save_path, num_episodes=3, fps=30):
    """Generate MP4 video of Atari gameplay"""

    print(f"\n{'='*70}")
    print(f"Generating {env_name} MP4 Video")
    print(f"{'='*70}\n")

    # Create environment with render_mode='rgb_array'
    env = gym.make(env_name, render_mode='rgb_array', frameskip=1)

    # Load agent
    state_shape = (4, 84, 84)
    action_dim = env.action_space.n

    agent = AdvancedPPOAgent(
        state_shape=state_shape,
        action_dim=action_dim,
        hidden_dim=512,
        use_cnn=True
    )

    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"Loaded model from {model_path}")
    else:
        print(f"Model not found at {model_path}")
        return

    all_frames = []
    episode_scores = []

    # Frame stacking
    frame_stack = deque(maxlen=4)

    for episode in range(num_episodes):
        print(f"\nRecording Episode {episode + 1}/{num_episodes}")

        state, info = env.reset()

        # Preprocess and stack frames
        state_processed = preprocess_atari_frame(state)
        frame_stack.clear()
        for _ in range(4):
            frame_stack.append(state_processed)
        state_stacked = np.stack(frame_stack, axis=0)

        steps = 0
        episode_reward = 0
        done = False

        while not done and steps < 10000:
            steps += 1

            # Get the actual rendered frame for video
            rendered_frame = env.render()
            all_frames.append(rendered_frame)

            # Select action using the trained policy (stochastic sampling)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state_stacked).unsqueeze(0).to(agent.device)
                action, _, _ = agent.policy_old.act(state_tensor)

            # Take action
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward

            # Preprocess and update frame stack
            next_state_processed = preprocess_atari_frame(next_state)
            frame_stack.append(next_state_processed)
            state_stacked = np.stack(frame_stack, axis=0)

            if done:
                # Hold final frame for 1 second
                for _ in range(fps):
                    all_frames.append(rendered_frame)
                break

        episode_scores.append(episode_reward)
        print(f"  Score: {episode_reward:.1f} | Steps: {steps} | Done: {done}")

    env.close()

    # Save as MP4
    print(f"\nSaving MP4 to {save_path}...")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    # Use imageio to write MP4
    imageio.mimsave(save_path, all_frames, fps=fps, codec='libx264', quality=8)

    print(f"\n{'='*70}")
    print(f"MP4 saved to: {save_path}")
    print(f"Total frames: {len(all_frames)}")
    print(f"Duration: {len(all_frames)/fps:.1f} seconds")
    print(f"Average score: {np.mean(episode_scores):.1f}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    # Atari games to generate videos for
    atari_games = [
        ("ALE/Breakout-v5", "models/ALE_Breakout-v5/best_model.pth", "results/breakout_gameplay.mp4"),
        ("ALE/Pong-v5", "models/ALE_Pong-v5/best_model.pth", "results/pong_gameplay.mp4"),
        ("ALE/SpaceInvaders-v5", "models/ALE_SpaceInvaders-v5/best_model.pth", "results/spaceinvaders_gameplay.mp4"),
    ]

    for env_name, model_path, save_path in atari_games:
        if os.path.exists(model_path):
            create_atari_mp4(
                env_name=env_name,
                model_path=model_path,
                save_path=save_path,
                num_episodes=3,
                fps=30
            )
        else:
            print(f"\nSkipping {env_name} - model not found at {model_path}")

    print("\nAll Atari videos generated!")
