"""
Simple video/GIF generation for GridWorld that doesn't require ffmpeg
"""
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import numpy as np
import torch
from PIL import Image
from advanced_gridworld_env import AdvancedGridWorldEnv
from advanced_ppo_agent import AdvancedPPOAgent
import os


def create_gridworld_gif(model_path="models/AdvancedGridWorld/best_model.pth",
                        save_path="results/gridworld_gameplay.gif",
                        num_episodes=2, fps=3):
    """Generate GIF of GridWorld gameplay"""

    print(f"\n{'='*70}")
    print(f"Generating GridWorld GIF/Images")
    print(f"{'='*70}\n")

    # Create environment
    env = AdvancedGridWorldEnv(size=10, num_enemies=2, num_coins=5, max_steps=200)

    # Load agent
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

        while steps < 200:
            steps += 1

            # Create frame
            fig = create_gridworld_frame(env, episode + 1, steps)

            # Convert to PIL Image
            fig.canvas.draw()
            buf = np.asarray(fig.canvas.buffer_rgba())
            img = Image.fromarray(buf[:, :, :3])  # RGB only
            all_frames.append(img)
            plt.close(fig)

            # Select action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(agent.device)
                action_probs, _ = agent.policy.forward(state_tensor)
                action = torch.argmax(action_probs).item()

            # Take action
            state, reward, terminated, truncated, info = env.step(action)

            if terminated or truncated:
                # Hold final frame
                for _ in range(fps * 2):
                    all_frames.append(img)
                break

        episode_scores.append(info['score'])
        print(f"  Score: {info['score']:.1f} | Steps: {steps}")

    env.close()

    # Save as GIF
    print(f"\nSaving GIF to {save_path}...")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    duration = int(1000 / fps)  # milliseconds per frame
    all_frames[0].save(
        save_path,
        save_all=True,
        append_images=all_frames[1:],
        duration=duration,
        loop=0
    )

    # Also save individual key frames
    frames_dir = save_path.replace('.gif', '_frames')
    os.makedirs(frames_dir, exist_ok=True)

    # Save every Nth frame
    step_size = max(1, len(all_frames) // 12)
    for i in range(0, len(all_frames), step_size):
        all_frames[i].save(f"{frames_dir}/frame_{i:04d}.png")

    print(f"\n{'='*70}")
    print(f"GIF saved to: {save_path}")
    print(f"Key frames saved to: {frames_dir}/")
    print(f"Total frames: {len(all_frames)}")
    print(f"Average score: {np.mean(episode_scores):.1f}")
    print(f"{'='*70}\n")


def create_gridworld_frame(env, episode_num, step_num):
    """Create a single GridWorld frame"""
    fig, ax = plt.subplots(figsize=(10, 10), dpi=100)
    size = env.size

    # Draw grid
    for i in range(size + 1):
        ax.axhline(i, color='gray', linewidth=0.5, alpha=0.5)
        ax.axvline(i, color='gray', linewidth=0.5, alpha=0.5)

    # Draw walls
    for wall in env.walls:
        ax.add_patch(Rectangle(wall, 1, 1, color='black', alpha=0.8))

    # Draw holes
    for hole in env.holes:
        ax.add_patch(Rectangle(hole, 1, 1, color='red', alpha=0.6))
        ax.text(hole[0] + 0.5, hole[1] + 0.5, 'X',
               ha='center', va='center', fontsize=14, color='white', weight='bold')

    # Draw door
    if not env.door_unlocked:
        ax.add_patch(Rectangle(env.locked_door, 1, 1, color='brown', alpha=0.7))
        ax.text(env.locked_door[0] + 0.5, env.locked_door[1] + 0.5, 'D',
               ha='center', va='center', fontsize=16, color='white', weight='bold')

    # Draw key
    if not env.has_key:
        ax.add_patch(Rectangle(env.key_pos, 1, 1, color='gold', alpha=0.3))
        ax.text(env.key_pos[0] + 0.5, env.key_pos[1] + 0.5, 'K',
               ha='center', va='center', fontsize=16, color='black', weight='bold')

    # Draw small goals
    for i, goal_pos in enumerate(env.small_goals):
        if not env.small_goals_collected[i]:
            ax.add_patch(Rectangle(goal_pos, 1, 1, color='lightgreen', alpha=0.4))
            ax.text(goal_pos[0] + 0.5, goal_pos[1] + 0.5, '*',
                   ha='center', va='center', fontsize=14, weight='bold')

    # Draw final goal
    ax.add_patch(Rectangle(env.final_goal, 1, 1, color='green', alpha=0.5))
    ax.text(env.final_goal[0] + 0.5, env.final_goal[1] + 0.5, 'G',
           ha='center', va='center', fontsize=18, color='white', weight='bold')

    # Draw coins
    for i, coin_pos in enumerate(env.coin_positions):
        if not env.coins_collected[i]:
            circle = Circle((coin_pos[0] + 0.5, coin_pos[1] + 0.5), 0.3,
                          color='gold', alpha=0.7, ec='orange', linewidth=2)
            ax.add_patch(circle)
            ax.text(coin_pos[0] + 0.5, coin_pos[1] + 0.5, '$',
                   ha='center', va='center', fontsize=10, weight='bold')

    # Draw enemies
    for enemy_pos in env.enemy_positions:
        ax.add_patch(Rectangle(enemy_pos, 1, 1, color='purple', alpha=0.6))
        ax.text(enemy_pos[0] + 0.5, enemy_pos[1] + 0.5, 'E',
               ha='center', va='center', fontsize=16, color='white', weight='bold')

    # Draw agent
    agent_x, agent_y = env.agent_pos
    ax.add_patch(Rectangle((agent_x, agent_y), 1, 1, color='blue', alpha=0.8))
    ax.text(agent_x + 0.5, agent_y + 0.5, 'A',
           ha='center', va='center', fontsize=18, color='white', weight='bold')

    # Info panel
    info_lines = [
        f"Ep {episode_num} | Step {step_num}",
        f"Score: {env.total_score:.1f}",
        f"Coins: {sum(env.coins_collected)}/{env.num_coins}"
    ]

    if env.has_key:
        info_lines.append("Has Key")
    if env.door_unlocked:
        info_lines.append("Door Open")

    info_text = " | ".join(info_lines)

    ax.text(size / 2, -0.7, info_text,
           ha='center', va='top', fontsize=12, weight='bold',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_title('Advanced GridWorld - PPO Agent Playing', fontsize=16, weight='bold', pad=20)
    ax.axis('off')

    plt.tight_layout()
    return fig


if __name__ == "__main__":
    create_gridworld_gif(
        model_path="models/AdvancedGridWorld/best_model.pth",
        save_path="results/gridworld_gameplay.gif",
        num_episodes=2,
        fps=3
    )
    print("\nDone! Open results/gridworld_gameplay.gif to see the animation.")
    print("Key frames are also saved as PNG images in results/gridworld_gameplay_frames/")
