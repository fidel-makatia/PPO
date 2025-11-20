"""
Generate video of trained CartPole agent using custom rendering (no pygame required)
Creates a simple visualization showing the cart and pole states
"""
import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

def generate_cartpole_video_custom():
    """Generate video of trained CartPole agent with custom visualization"""

    model_path = "models/CartPole-v1-SB3/ppo_cartpole.zip"
    video_dir = "videos/CartPole-v1-SB3"
    os.makedirs(video_dir, exist_ok=True)

    print(f"{'='*70}")
    print(f"Generating CartPole Video with Trained PPO Agent")
    print(f"Using custom rendering (no pygame required)")
    print(f"{'='*70}\n")

    # Load the trained model
    print(f"Loading model from: {model_path}")
    model = PPO.load(model_path)
    print(f"Model loaded successfully!\n")

    # Create environment without rendering
    env = gym.make("CartPole-v1")

    n_episodes = 3
    all_states = []
    all_actions = []
    episode_rewards = []

    print(f"Running {n_episodes} episodes...")
    print(f"{'='*70}\n")

    for episode in range(n_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False
        steps = 0
        episode_states = []
        episode_actions = []

        while not done:
            # Use deterministic actions for evaluation
            action, _ = model.predict(obs, deterministic=True)
            episode_states.append(obs.copy())
            episode_actions.append(action)

            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += reward
            steps += 1
            done = terminated or truncated

        all_states.append(episode_states)
        all_actions.append(episode_actions)
        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}: Reward = {episode_reward:.0f}, Steps = {steps}")

    env.close()

    print(f"\n{'='*70}")
    print(f"Simulation Complete!")
    print(f"Average reward: {np.mean(episode_rewards):.2f}")
    print(f"Min reward: {np.min(episode_rewards):.0f}")
    print(f"Max reward: {np.max(episode_rewards):.0f}")
    print(f"{'='*70}\n")

    # Create visualization
    print("Creating video visualization...")

    # Use the best episode for video
    best_episode_idx = np.argmax(episode_rewards)
    states = all_states[best_episode_idx]
    actions = all_actions[best_episode_idx]

    fig, ax = plt.subplots(figsize=(10, 6))

    def draw_cartpole(state, action, step, total_steps):
        ax.clear()

        # Extract state variables
        cart_pos = state[0]
        cart_vel = state[1]
        pole_angle = state[2]
        pole_vel = state[3]

        # Drawing parameters
        cart_width = 0.5
        cart_height = 0.3
        pole_length = 1.0

        # Set limits
        ax.set_xlim(-2.4, 2.4)
        ax.set_ylim(-0.5, 2.0)
        ax.set_aspect('equal')

        # Draw track
        ax.plot([-2.4, 2.4], [0, 0], 'k-', linewidth=2)

        # Draw cart
        cart = patches.Rectangle((cart_pos - cart_width/2, 0),
                                 cart_width, cart_height,
                                 linewidth=2, edgecolor='blue',
                                 facecolor='lightblue')
        ax.add_patch(cart)

        # Draw pole
        pole_end_x = cart_pos + pole_length * np.sin(pole_angle)
        pole_end_y = cart_height + pole_length * np.cos(pole_angle)
        ax.plot([cart_pos, pole_end_x],
               [cart_height, pole_end_y],
               'r-', linewidth=3)

        # Draw pole pivot
        ax.plot(cart_pos, cart_height, 'ko', markersize=8)

        # Add info text
        action_text = "LEFT" if action == 0 else "RIGHT"
        info_text = f"Step: {step}/{total_steps}\n"
        info_text += f"Action: {action_text}\n"
        info_text += f"Cart Position: {cart_pos:.3f}\n"
        info_text += f"Cart Velocity: {cart_vel:.3f}\n"
        info_text += f"Pole Angle: {pole_angle:.3f}\n"
        info_text += f"Pole Velocity: {pole_vel:.3f}"

        ax.text(0.02, 0.98, info_text, transform=ax.transAxes,
               verticalalignment='top', fontfamily='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

        ax.set_title(f"CartPole-v1 - PPO Trained Agent (Episode Reward: {episode_rewards[best_episode_idx]:.0f})",
                    fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)

    # Generate frames and save as video
    video_path = f"{video_dir}/cartpole_trained_agent.mp4"
    print(f"Saving video to: {video_path}")

    frames = []
    for i, (state, action) in enumerate(zip(states, actions)):
        draw_cartpole(state, action, i+1, len(states))
        fig.canvas.draw()

        # Convert to numpy array
        data = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        data = data.reshape(fig.canvas.get_width_height()[::-1] + (4,))
        frames.append(data[:, :, :3])  # Remove alpha channel

    plt.close()

    # Save frames as video using imageio
    import imageio
    imageio.mimsave(video_path, frames, fps=20)

    print(f"Video saved successfully!")
    print(f"{'='*70}\n")

    return episode_rewards, video_path


if __name__ == "__main__":
    print(f"\n{'='*70}")
    print("CARTPOLE VIDEO GENERATION (CUSTOM RENDERING)")
    print(f"{'='*70}\n")

    rewards, video_path = generate_cartpole_video_custom()

    print(f"\n{'='*70}")
    print("VIDEO GENERATION COMPLETE!")
    print(f"{'='*70}")
    print(f"The trained CartPole agent achieved:")
    print(f"  - Average score: {np.mean(rewards):.2f}")
    print(f"  - Scores: {[int(r) for r in rewards]}")
    print(f"  - Video saved to: {video_path}")
    print(f"\nThis video is perfect for your PPO presentation!")
    print(f"{'='*70}\n")
