"""
Generate CartPole video using imageio (works without pygame/opencv)
"""
import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import imageio
import os
from PIL import Image, ImageDraw, ImageFont

def add_text_to_frame(frame, text):
    """Add text overlay to frame using PIL"""
    img = Image.fromarray(frame)
    draw = ImageDraw.Draw(img)

    # Try to use a nice font, fallback to default if not available
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()

    # Add black background rectangle for text
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    # Draw background rectangle
    draw.rectangle([(5, 5), (text_width + 15, text_height + 15)],
                   fill=(0, 0, 0, 180))

    # Draw text
    draw.text((10, 10), text, fill=(255, 255, 255), font=font)

    return np.array(img)

def generate_video():
    print("Loading trained PPO model...")
    model = PPO.load("models/CartPole-v1-SB3/ppo_cartpole")

    # Create environment - try to use rgb_array_list for better rendering
    try:
        env = gym.make("CartPole-v1", render_mode="rgb_array")
    except Exception as e:
        print(f"Warning: {e}")
        print("Trying alternative rendering method...")
        env = gym.make("CartPole-v1")

    print("Recording episodes...")
    frames = []
    num_episodes = 5  # Longer video as requested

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

            # Try to render frame
            try:
                frame = env.render()
                if frame is not None:
                    # Add text overlay
                    text = f"Episode {episode+1}/5 | Step {step} | Score {episode_reward:.0f}"
                    frame_with_text = add_text_to_frame(frame, text)
                    frames.append(frame_with_text)
            except Exception as e:
                print(f"  Render error: {e}")
                break

            if done:
                print(f"  Finished: {step} steps, score {episode_reward:.0f}")
                # Hold final frame for 1 second
                if frame is not None:
                    for _ in range(30):
                        frames.append(frame_with_text)

    env.close()

    if len(frames) == 0:
        print("\nError: No frames captured! The environment may not support rgb_array rendering.")
        return

    print(f"\nCaptured {len(frames)} frames")
    print(f"Video duration: {len(frames)/30:.1f} seconds")

    # Save video using imageio
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/ppo_cartpole_demo.mp4"

    print(f"\nSaving video to: {output_path}")

    try:
        imageio.mimsave(output_path, frames, fps=30, codec='libx264', quality=8)
        print("Video saved successfully!")
    except Exception as e:
        print(f"Error saving MP4: {e}")
        print("Trying to save as GIF instead...")
        output_path = f"{output_dir}/ppo_cartpole_demo.gif"
        imageio.mimsave(output_path, frames[::2], fps=15, loop=0)  # Every 2nd frame for smaller GIF
        print(f"GIF saved to: {output_path}")

if __name__ == "__main__":
    generate_video()
