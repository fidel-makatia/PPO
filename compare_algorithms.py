"""
Compare PPO, A2C, and TRPO performance on CartPole-v1
Creates comprehensive comparison visualizations for presentation
"""
import json
import numpy as np
import matplotlib.pyplot as plt
import os


def load_training_data(algorithm_dirs):
    """Load training data for all algorithms"""
    data = {}

    for alg_name, dir_path in algorithm_dirs.items():
        json_path = f"{dir_path}/training_data.json"
        if os.path.exists(json_path):
            with open(json_path, 'r') as f:
                data[alg_name] = json.load(f)
                print(f"Loaded {alg_name} data: {len(data[alg_name]['episode_rewards'])} episodes")
        else:
            print(f"Warning: {json_path} not found")

    return data


def compute_running_average(rewards, window=100):
    """Compute running average of rewards"""
    running_avgs = []
    for i in range(len(rewards)):
        start_idx = max(0, i - window + 1)
        running_avgs.append(np.mean(rewards[start_idx:i+1]))
    return running_avgs


def create_comparison_plots():
    """Create comparison plots for PPO, A2C, and TRPO"""

    # Define algorithm directories
    algorithm_dirs = {
        'PPO': 'models/CartPole-v1-SB3',
        'Vanilla PG': 'models/CartPole-v1-VPG',
        'A2C': 'models/CartPole-v1-A2C'
    }

    # Load data
    data = load_training_data(algorithm_dirs)

    if len(data) == 0:
        print("No training data found!")
        return

    # Create output directory
    comparison_dir = "results/algorithm_comparison"
    os.makedirs(comparison_dir, exist_ok=True)

    # Color scheme
    colors = {
        'PPO': '#1f77b4',      # Blue
        'Vanilla PG': '#2ca02c', # Green
        'A2C': '#ff7f0e'       # Orange
    }

    # Figure 1: Rewards vs Timesteps with Running Average
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    for alg_name, alg_data in data.items():
        timesteps = alg_data['timesteps']
        rewards = alg_data['episode_rewards']
        running_avg = compute_running_average(rewards, window=100)

        # Plot raw rewards (transparent)
        ax1.plot(timesteps, rewards, alpha=0.2, color=colors[alg_name])

        # Plot running average
        ax1.plot(timesteps, running_avg, label=f'{alg_name}',
                linewidth=2, color=colors[alg_name])

        # Plot final section zoomed
        if len(timesteps) >= 100:
            ax2.plot(timesteps[-100:], running_avg[-100:], label=f'{alg_name}',
                    linewidth=2, color=colors[alg_name])

    # Removed threshold lines for cleaner visualization

    ax1.set_xlabel('Timesteps', fontsize=12)
    ax1.set_ylabel('Episode Reward', fontsize=12)
    ax1.set_title('Training Progress: PPO vs A2C vs TRPO', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel('Timesteps', fontsize=12)
    ax2.set_ylabel('Running Average (100 episodes)', fontsize=12)
    ax2.set_title('Final 100 Episodes', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f"{comparison_dir}/training_comparison.png", dpi=150)
    plt.close()
    print(f"Saved: {comparison_dir}/training_comparison.png")

    # Figure 2: Sample Efficiency Comparison (Timesteps to reach thresholds)
    fig, ax = plt.subplots(figsize=(10, 6))

    thresholds = [100, 200, 300, 400, 450, 475]
    algorithm_names = list(data.keys())

    x = np.arange(len(thresholds))
    width = 0.25

    for i, alg_name in enumerate(algorithm_names):
        timesteps_to_threshold = []
        rewards = data[alg_name]['episode_rewards']
        timesteps = data[alg_name]['timesteps']
        running_avg = compute_running_average(rewards, window=100)

        for threshold in thresholds:
            # Find first timestep where running average >= threshold
            achieved = False
            for j, avg in enumerate(running_avg):
                if avg >= threshold:
                    timesteps_to_threshold.append(timesteps[j])
                    achieved = True
                    break
            if not achieved:
                timesteps_to_threshold.append(timesteps[-1] if timesteps else 0)

        ax.bar(x + i*width, timesteps_to_threshold, width,
              label=alg_name, color=colors[alg_name], alpha=0.8)

    ax.set_xlabel('Performance Threshold', fontsize=12)
    ax.set_ylabel('Timesteps Required', fontsize=12)
    ax.set_title('Sample Efficiency: Timesteps to Reach Performance Thresholds',
                fontsize=14, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels([f'{t}' for t in thresholds])
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(f"{comparison_dir}/sample_efficiency.png", dpi=150)
    plt.close()
    print(f"Saved: {comparison_dir}/sample_efficiency.png")

    # Figure 3: Best Performance Over Time (Curve)
    fig, ax = plt.subplots(figsize=(12, 6))

    for alg_name, alg_data in data.items():
        timesteps = alg_data['timesteps']
        rewards = alg_data['episode_rewards']

        # Calculate best average at each point (rolling max of 100-episode average)
        best_avgs_over_time = []
        for i in range(len(rewards)):
            if i < 99:
                # Not enough episodes yet, use what we have
                best_avgs_over_time.append(np.mean(rewards[:i+1]))
            else:
                # Calculate best 100-episode average up to this point
                best_so_far = max([np.mean(rewards[max(0, j-99):j+1])
                                   for j in range(99, i+1)])
                best_avgs_over_time.append(best_so_far)

        # Plot best average curve
        ax.plot(timesteps, best_avgs_over_time, label=f'{alg_name}',
                linewidth=3, color=colors[alg_name])

    ax.set_xlabel('Timesteps', fontsize=12)
    ax.set_ylabel('Best Average Reward (100 episodes)', fontsize=12)
    ax.set_title('Best Performance Evolution: PPO vs Vanilla PG vs A2C',
                fontsize=14, fontweight='bold')
    ax.legend(fontsize=12, loc='lower right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, 520)

    plt.tight_layout()
    plt.savefig(f"{comparison_dir}/best_performance_curve.png", dpi=150)
    plt.close()
    print(f"Saved: {comparison_dir}/best_performance_curve.png")

    # Print summary statistics (Best Average only)
    print(f"\n{'='*70}")
    print("ALGORITHM COMPARISON SUMMARY (Best Performance)")
    print(f"{'='*70}")
    for alg_name in algorithm_names:
        print(f"\n{alg_name}:")
        print(f"  Best Average (100 eps):  {data[alg_name]['best_avg']:.2f}")
        print(f"  Total Episodes:          {len(data[alg_name]['episode_rewards'])}")
        print(f"  Total Timesteps:         {data[alg_name]['timesteps'][-1]}")

    print(f"\n{'='*70}")
    print("WINNER: ", end="")
    winner = max(algorithm_names, key=lambda x: data[x]['best_avg'])
    print(f"{winner} with {data[winner]['best_avg']:.2f} best average!")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    print(f"\n{'='*70}")
    print("ALGORITHM COMPARISON: PPO vs A2C vs TRPO")
    print(f"{'='*70}\n")

    create_comparison_plots()

    print(f"\n{'='*70}")
    print("COMPARISON COMPLETE!")
    print(f"{'='*70}")
    print("Visualizations saved to: results/algorithm_comparison/")
    print(f"{'='*70}\n")
