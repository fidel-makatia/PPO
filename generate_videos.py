import gymnasium as gym
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from matplotlib.patches import Rectangle, Circle
from advanced_gridworld_env import AdvancedGridWorldEnv
from advanced_ppo_agent import AdvancedPPOAgent
import os
from PIL import Image
from collections import deque


def preprocess_atari_frame(frame):
    """Preprocess Atari frame"""
    if len(frame.shape) == 3:
        gray = np.dot(frame[..., :3], [0.299, 0.587, 0.114])
    else:
        gray = frame

    img = Image.fromarray(gray.astype(np.uint8))
    img = img.resize((84, 84), Image.Resampling.BILINEAR)
    processed = np.array(img, dtype=np.float32) / 255.0

    return processed


def generate_gridworld_video(model_path, save_path="results/gridworld_gameplay.mp4",
                             num_episodes=3, fps=5):
    """
    Generate MP4 video of the agent playing GridWorld

    Args:
        model_path: Path to trained model
        save_path: Where to save the video
        num_episodes: Number of episodes to record
        fps: Frames per second
    """

    print(f"\n{'='*70}")
    print(f"Generating GridWorld Video")
    print(f"{'='*70}\n")

    # Create environment
    env = AdvancedGridWorldEnv(size=10, num_enemies=2, num_coins=5, max_steps=200)

    # Load trained agent
    state_shape = env.observation_space.shape
    action_dim = env.action_space.n

    agent = AdvancedPPOAgent(
        state_shape=state_shape,
        action_dim=action_dim,
        hidden_dim=512,
        use_cnn=False
    )

    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"Loaded model from {model_path}")
    else:
        print(f"Model not found at {model_path}")
        return

    # Collect frames from multiple episodes
    all_frames = []
    episode_scores = []
    action_names = ['Up', 'Down', 'Left', 'Right']

    for episode in range(num_episodes):
        print(f"\nRecording Episode {episode + 1}/{num_episodes}")

        state, _ = env.reset()
        episode_frames = []
        steps = 0

        while steps < 200:
            steps += 1

            # Render current state
            fig = render_gridworld_frame(env, episode + 1, steps)

            # Convert figure to image array using proper method
            fig.canvas.draw()
            buf = fig.canvas.buffer_rgba()
            frame = np.asarray(buf)
            # Convert RGBA to RGB
            frame = frame[:, :, :3]
            episode_frames.append(frame)
            plt.close(fig)

            # Select action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(agent.device)
                action_probs, state_value = agent.policy.forward(state_tensor)
                action = torch.argmax(action_probs).item()

            # Take action
            state, reward, terminated, truncated, info = env.step(action)

            if terminated or truncated:
                # Add final frame a few times to pause
                for _ in range(fps * 2):
                    episode_frames.append(frame)
                break

        episode_scores.append(info['score'])
        all_frames.extend(episode_frames)
        print(f"  Episode Score: {info['score']:.1f} | Steps: {steps}")

    env.close()

    # Create video
    print(f"\nCreating video at {save_path}...")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.axis('off')

    def init():
        ax.clear()
        ax.axis('off')
        return []

    def animate(frame_idx):
        ax.clear()
        ax.axis('off')
        ax.imshow(all_frames[frame_idx])
        return []

    anim = FuncAnimation(fig, animate, init_func=init,
                        frames=len(all_frames), interval=1000/fps, blit=True)

    # Save as MP4
    writer = FFMpegWriter(fps=fps, bitrate=1800)
    anim.save(save_path, writer=writer)
    plt.close()

    print(f"\n{'='*70}")
    print(f"Video saved to: {save_path}")
    print(f"Total frames: {len(all_frames)}")
    print(f"Average score: {np.mean(episode_scores):.1f}")
    print(f"{'='*70}\n")

    return save_path


def render_gridworld_frame(env, episode_num, step_num):
    """Render a single frame of GridWorld"""
    fig, ax = plt.subplots(figsize=(10, 10))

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

    # Draw locked door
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
        f"Episode {episode_num} | Step {step_num}",
        f"Score: {env.total_score:.1f}",
        f"Coins: {sum(env.coins_collected)}/{env.num_coins}"
    ]

    if env.has_key:
        info_lines.append("[K] Key Collected")
    if env.door_unlocked:
        info_lines.append("[D] Door Unlocked")

    info_text = " | ".join(info_lines)

    ax.text(size / 2, -0.7, info_text,
           ha='center', va='top', fontsize=14, weight='bold',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    ax.set_xlim(0, size)
    ax.set_ylim(0, size)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.set_title('Advanced GridWorld - PPO Agent', fontsize=18, weight='bold', pad=20)
    ax.axis('off')

    plt.tight_layout()
    return fig


def test_and_visualize_all_environments():
    """Test all three environments and generate comprehensive results"""

    print("\n" + "="*70)
    print("TESTING AND VISUALIZATION FOR ALL ENVIRONMENTS")
    print("="*70 + "\n")

    results = {}

    # 1. Advanced GridWorld
    print("\n>>> Testing Advanced GridWorld...")
    if os.path.exists("models/AdvancedGridWorld/best_model.pth"):
        gridworld_results = test_gridworld("models/AdvancedGridWorld/best_model.pth", num_episodes=20)
        results['GridWorld'] = gridworld_results

        # Generate video
        generate_gridworld_video(
            "models/AdvancedGridWorld/best_model.pth",
            "results/gridworld_gameplay.mp4",
            num_episodes=3,
            fps=5
        )
    else:
        print("GridWorld model not found!")

    # 2. LunarLander
    print("\n>>> Testing LunarLander...")
    if os.path.exists("models/LunarLander-v3/best_model.pth"):
        lunar_results = test_standard_env(
            "LunarLander-v3",
            "models/LunarLander-v3/best_model.pth",
            num_episodes=20
        )
        results['LunarLander'] = lunar_results
        visualize_standard_env_results(lunar_results, "LunarLander-v3", "results/lunarlander_results.png")
    else:
        print("LunarLander model not found!")

    # 3. Acrobot
    print("\n>>> Testing Acrobot...")
    if os.path.exists("models/Acrobot-v1/best_model.pth"):
        acrobot_results = test_standard_env(
            "Acrobot-v1",
            "models/Acrobot-v1/best_model.pth",
            num_episodes=20
        )
        results['Acrobot'] = acrobot_results
        visualize_standard_env_results(acrobot_results, "Acrobot-v1", "results/acrobot_results.png")
    else:
        print("Acrobot model not found!")

    # Create comprehensive comparison
    create_comparison_plot(results, "results/all_envs_comparison.png")

    print("\n" + "="*70)
    print("ALL TESTING AND VISUALIZATION COMPLETED!")
    print("="*70 + "\n")

    return results


def test_gridworld(model_path, num_episodes=20):
    """Test GridWorld and return detailed results"""

    env = AdvancedGridWorldEnv(size=10, num_enemies=2, num_coins=5, max_steps=200)
    agent = AdvancedPPOAgent(state_shape=env.observation_space.shape,
                             action_dim=env.action_space.n,
                             hidden_dim=512, use_cnn=False)
    agent.load(model_path)

    scores = []
    lengths = []
    successes = 0

    for episode in range(num_episodes):
        state, _ = env.reset()
        steps = 0

        while steps < 200:
            steps += 1

            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(agent.device)
                action_probs, _ = agent.policy.forward(state_tensor)
                action = torch.argmax(action_probs).item()

            state, reward, terminated, truncated, info = env.step(action)

            if terminated or truncated:
                if info['score'] > 40:  # Reached goal
                    successes += 1
                break

        scores.append(info['score'])
        lengths.append(steps)

    env.close()

    results = {
        'scores': scores,
        'lengths': lengths,
        'mean_score': np.mean(scores),
        'std_score': np.std(scores),
        'mean_length': np.mean(lengths),
        'success_rate': successes / num_episodes * 100
    }

    print(f"\nGridWorld Results:")
    print(f"  Mean Score: {results['mean_score']:.2f} ± {results['std_score']:.2f}")
    print(f"  Mean Length: {results['mean_length']:.1f}")
    print(f"  Success Rate: {results['success_rate']:.1f}%")

    return results


def test_standard_env(env_name, model_path, num_episodes=20, use_cnn=False):
    """Test standard Gym environment"""

    env = gym.make(env_name)

    if use_cnn:
        state_shape = (4, 84, 84)
    else:
        state_shape = env.observation_space.shape

    agent = AdvancedPPOAgent(state_shape=state_shape,
                             action_dim=env.action_space.n,
                             hidden_dim=512, use_cnn=use_cnn)
    agent.load(model_path)

    scores = []
    lengths = []

    if use_cnn:
        frame_stack = deque(maxlen=4)

    for episode in range(num_episodes):
        state, _ = env.reset()

        if use_cnn:
            state = preprocess_atari_frame(state)
            frame_stack.clear()
            for _ in range(4):
                frame_stack.append(state)
            state = np.stack(frame_stack, axis=0)

        episode_reward = 0
        steps = 0

        while steps < 1000:
            steps += 1

            with torch.no_grad():
                if not use_cnn:
                    state_tensor = torch.FloatTensor(state).to(agent.device)
                else:
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(agent.device)
                action_probs, _ = agent.policy.forward(state_tensor)
                action = torch.argmax(action_probs).item()

            next_state, reward, terminated, truncated, info = env.step(action)

            if use_cnn:
                next_state_processed = preprocess_atari_frame(next_state)
                frame_stack.append(next_state_processed)
                next_state = np.stack(frame_stack, axis=0)

            episode_reward += reward
            state = next_state

            if terminated or truncated:
                break

        scores.append(episode_reward)
        lengths.append(steps)

    env.close()

    results = {
        'scores': scores,
        'lengths': lengths,
        'mean_score': np.mean(scores),
        'std_score': np.std(scores),
        'mean_length': np.mean(lengths)
    }

    print(f"\n{env_name} Results:")
    print(f"  Mean Score: {results['mean_score']:.2f} ± {results['std_score']:.2f}")
    print(f"  Mean Length: {results['mean_length']:.1f}")

    return results


def visualize_standard_env_results(results, env_name, save_path):
    """Visualize results for standard environments"""

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Score distribution
    axes[0].hist(results['scores'], bins=15, edgecolor='black', alpha=0.7, color='skyblue')
    axes[0].axvline(results['mean_score'], color='r', linestyle='--', linewidth=2,
                   label=f'Mean: {results["mean_score"]:.1f}')
    axes[0].set_xlabel('Score')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title('Score Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Scores over episodes
    axes[1].plot(results['scores'], marker='o', linewidth=2, markersize=4)
    axes[1].axhline(results['mean_score'], color='r', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Score')
    axes[1].set_title('Scores Over Episodes')
    axes[1].grid(True, alpha=0.3)

    # Episode lengths
    axes[2].plot(results['lengths'], marker='s', linewidth=2, markersize=4, color='orange')
    axes[2].axhline(results['mean_length'], color='r', linestyle='--', linewidth=2)
    axes[2].set_xlabel('Episode')
    axes[2].set_ylabel('Episode Length')
    axes[2].set_title('Episode Lengths')
    axes[2].grid(True, alpha=0.3)

    plt.suptitle(f'{env_name} - Test Results\nMean Score: {results["mean_score"]:.2f} ± {results["std_score"]:.2f}',
                 fontsize=14, weight='bold')
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"Visualization saved to {save_path}")


def create_comparison_plot(results, save_path):
    """Create comparison plot for all environments"""

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    env_names = list(results.keys())
    mean_scores = [results[env]['mean_score'] for env in env_names]
    std_scores = [results[env]['std_score'] for env in env_names]
    mean_lengths = [results[env]['mean_length'] for env in env_names]

    colors = ['#3498db', '#2ecc71', '#e74c3c']

    # Mean scores comparison
    axes[0].bar(env_names, mean_scores, yerr=std_scores, capsize=5,
               color=colors, alpha=0.7, edgecolor='black')
    axes[0].set_ylabel('Mean Score')
    axes[0].set_title('Average Performance Across Environments')
    axes[0].grid(True, alpha=0.3, axis='y')

    # Episode lengths comparison
    axes[1].bar(env_names, mean_lengths, color=colors, alpha=0.7, edgecolor='black')
    axes[1].set_ylabel('Mean Episode Length')
    axes[1].set_title('Average Episode Length')
    axes[1].grid(True, alpha=0.3, axis='y')

    # Success metrics
    if 'success_rate' in results.get('GridWorld', {}):
        success_rates = [results.get(env, {}).get('success_rate', 0) for env in env_names]
        axes[2].bar(env_names, success_rates, color=colors, alpha=0.7, edgecolor='black')
        axes[2].set_ylabel('Success Rate (%)')
        axes[2].set_title('Success Rate')
        axes[2].set_ylim([0, 100])
        axes[2].grid(True, alpha=0.3, axis='y')
    else:
        axes[2].axis('off')

    plt.suptitle('PPO Performance Comparison - All Environments', fontsize=16, weight='bold')
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()

    print(f"Comparison plot saved to {save_path}")


if __name__ == "__main__":
    test_and_visualize_all_environments()
