"""
MP4 video generation using imageio
"""
import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import numpy as np
import torch
import imageio
from advanced_gridworld_env import AdvancedGridWorldEnv
from advanced_ppo_agent import AdvancedPPOAgent
import os


def create_gridworld_mp4(model_path="models/AdvancedGridWorld/best_model.pth",
                         save_path="results/gridworld_gameplay.mp4",
                         num_episodes=3, fps=5):
    """Generate MP4 video of GridWorld gameplay"""

    print(f"\n{'='*70}")
    print(f"Generating GridWorld MP4 Video")
    print(f"{'='*70}\n")

    # Create environment
    env = AdvancedGridWorldEnv(size=10, num_enemies=2, num_coins=5, max_steps=200)

    # Load agent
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
        done = False

        while not done and steps < 200:
            steps += 1

            # Create frame BEFORE taking action (to show current state)
            fig = create_gridworld_frame(env, episode + 1, steps)

            # Convert to numpy array
            fig.canvas.draw()
            buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
            # Convert RGBA to RGB
            frame = buf[:, :, :3]
            all_frames.append(frame)
            plt.close(fig)

            # Select action using the trained policy (stochastic sampling)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(agent.device)
                action, _, _ = agent.policy_old.act(state_tensor)

            # Take action
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            state = next_state

            if done:
                # Create final frame showing end state
                fig = create_gridworld_frame(env, episode + 1, steps + 1)
                fig.canvas.draw()
                buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
                buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))
                frame = buf[:, :, :3]

                # Hold final frame for 2 seconds
                for _ in range(fps * 2):
                    all_frames.append(frame)
                plt.close(fig)
                break

        episode_scores.append(info.get('score', 0))
        print(f"  Score: {info.get('score', 0):.1f} | Steps: {steps} | Done: {done}")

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


def create_gridworld_frame(env, episode_num, step_num):
    """Create a single GridWorld frame"""
    fig, ax = plt.subplots(figsize=(12, 12), dpi=100)
    size = env.size

    # Dark background for better visibility
    ax.set_facecolor('#f0f0f0')

    # Draw grid
    for i in range(size + 1):
        ax.axhline(i, color='gray', linewidth=1, alpha=0.3)
        ax.axvline(i, color='gray', linewidth=1, alpha=0.3)

    # Draw walls (black)
    for wall in env.walls:
        ax.add_patch(Rectangle(wall, 1, 1, color='#2c2c2c', alpha=1.0))

    # Draw holes (red with X)
    for hole in env.holes:
        ax.add_patch(Rectangle(hole, 1, 1, color='#ff4444', alpha=0.8))
        ax.text(hole[0] + 0.5, hole[1] + 0.5, 'X',
               ha='center', va='center', fontsize=18, color='white', weight='bold')

    # Draw door (brown)
    if not env.door_unlocked:
        ax.add_patch(Rectangle(env.locked_door, 1, 1, color='#8B4513', alpha=0.9))
        ax.text(env.locked_door[0] + 0.5, env.locked_door[1] + 0.5, 'DOOR',
               ha='center', va='center', fontsize=12, color='white', weight='bold')

    # Draw key (gold)
    if not env.has_key:
        ax.add_patch(Rectangle(env.key_pos, 1, 1, color='#FFD700', alpha=0.6))
        ax.text(env.key_pos[0] + 0.5, env.key_pos[1] + 0.5, 'KEY',
               ha='center', va='center', fontsize=12, color='black', weight='bold')

    # Draw small goals (light green)
    for i, goal_pos in enumerate(env.small_goals):
        if not env.small_goals_collected[i]:
            ax.add_patch(Rectangle(goal_pos, 1, 1, color='#90EE90', alpha=0.6))
            ax.text(goal_pos[0] + 0.5, goal_pos[1] + 0.5, 'GOAL',
                   ha='center', va='center', fontsize=10, weight='bold')

    # Draw final goal (green)
    ax.add_patch(Rectangle(env.final_goal, 1, 1, color='#228B22', alpha=0.8))
    ax.text(env.final_goal[0] + 0.5, env.final_goal[1] + 0.5, 'FINISH',
           ha='center', va='center', fontsize=12, color='white', weight='bold')

    # Draw coins (gold circles)
    for i, coin_pos in enumerate(env.coin_positions):
        if not env.coins_collected[i]:
            circle = Circle((coin_pos[0] + 0.5, coin_pos[1] + 0.5), 0.35,
                          color='#FFD700', alpha=0.9, ec='#FFA500', linewidth=3)
            ax.add_patch(circle)
            ax.text(coin_pos[0] + 0.5, coin_pos[1] + 0.5, '$',
                   ha='center', va='center', fontsize=14, weight='bold', color='black')

    # Draw enemies (purple)
    for enemy_pos in env.enemy_positions:
        ax.add_patch(Rectangle(enemy_pos, 1, 1, color='#9370DB', alpha=0.8))
        ax.text(enemy_pos[0] + 0.5, enemy_pos[1] + 0.5, 'ENEMY',
               ha='center', va='center', fontsize=11, color='white', weight='bold')

    # Draw agent (blue)
    agent_x, agent_y = env.agent_pos
    ax.add_patch(Rectangle((agent_x, agent_y), 1, 1, color='#4169E1', alpha=0.9))
    ax.text(agent_x + 0.5, agent_y + 0.5, 'AGENT',
           ha='center', va='center', fontsize=11, color='white', weight='bold')

    # Info panel at top
    info_parts = [
        f"Episode: {episode_num}",
        f"Step: {step_num}/200",
        f"Score: {env.total_score:.1f}",
        f"Coins: {sum(env.coins_collected)}/{env.num_coins}"
    ]

    if env.has_key:
        info_parts.append("✓ Key")
    if env.door_unlocked:
        info_parts.append("✓ Door")

    info_text = "  |  ".join(info_parts)

    # Title and info
    ax.set_title('PPO Agent - Advanced GridWorld Navigation',
                fontsize=18, weight='bold', pad=30, color='#2c2c2c')

    ax.text(size / 2, -1.0, info_text,
           ha='center', va='top', fontsize=14, weight='bold',
           bbox=dict(boxstyle='round,pad=0.8', facecolor='#ffffcc', alpha=0.9, edgecolor='#cccc00', linewidth=2))

    # Legend
    legend_text = "■ Agent  ■ Enemy  ■ Goal  ● Coin  ■ Door  ■ Key  ■ Hole"
    ax.text(size / 2, size + 0.5, legend_text,
           ha='center', va='bottom', fontsize=11,
           bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.8))

    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.axis('off')

    plt.tight_layout()
    return fig


if __name__ == "__main__":
    create_gridworld_mp4(
        model_path="models/AdvancedGridWorld/best_model.pth",
        save_path="results/gridworld_gameplay.mp4",
        num_episodes=3,
        fps=5
    )
    print("\nDone! Open results/gridworld_gameplay.mp4 to watch the video.")
