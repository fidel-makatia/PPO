"""
Presentation Demo Script for PPO Implementation
This script provides an interactive demo of the trained PPO agents
"""

import gymnasium as gym
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from gridworld_env import GridWorldEnv
from ppo_agent import PPOAgent
import time


def demo_gridworld(model_path="models/GridWorld/best_model.pth", episodes=3):
    """
    Interactive demo of GridWorld agent
    Shows step-by-step how the agent navigates the environment
    """
    print("\n" + "="*60)
    print("GRIDWORLD ENVIRONMENT DEMO")
    print("="*60)
    print("\nEnvironment Details:")
    print("  - 5x5 grid")
    print("  - Agent (A) starts at top-left (0,0)")
    print("  - Goal (G) at bottom-right (4,4)")
    print("  - Holes (H) cause termination with -5 reward")
    print("  - Goal gives +10 reward")
    print("  - Each step costs -0.1")
    print("="*60 + "\n")

    # Create environment
    env = GridWorldEnv(size=5)

    # Load trained agent
    agent = PPOAgent(state_dim=2, action_dim=4, hidden_dim=128)
    agent.load(model_path)

    action_names = ['Up', 'Down', 'Left', 'Right']

    for ep in range(episodes):
        print(f"\nEpisode {ep + 1}/{episodes}")
        print("-" * 40)

        state, _ = env.reset()
        total_reward = 0
        steps = 0

        trajectory = []

        while steps < 50:
            steps += 1

            # Select action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(agent.device)
                action_probs, state_value = agent.policy.forward(state_tensor)
                action = torch.argmax(action_probs).item()

            trajectory.append({
                'step': steps,
                'state': state.copy(),
                'action': action,
                'action_probs': action_probs.cpu().numpy(),
                'state_value': state_value.item()
            })

            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward

            print(f"  Step {steps}: Position ({state[0]:.0f},{state[1]:.0f}) -> "
                  f"Action: {action_names[action]:5s} -> "
                  f"Reward: {reward:6.2f} | Value: {state_value.item():6.2f}")

            state = next_state

            if terminated or truncated:
                print(f"  Episode ended: {'GOAL REACHED!' if reward > 0 else 'Fell in hole' if reward < -1 else 'Timeout'}")
                break

        print(f"  Total Reward: {total_reward:.2f} | Steps: {steps}")

    env.close()
    print("\n" + "="*60 + "\n")


def demo_cartpole(model_path="models/CartPole-v1/best_model.pth", episodes=3):
    """
    Interactive demo of CartPole agent
    Shows performance statistics
    """
    print("\n" + "="*60)
    print("CARTPOLE ENVIRONMENT DEMO")
    print("="*60)
    print("\nEnvironment Details:")
    print("  - Balance a pole on a moving cart")
    print("  - 4D state: [cart_pos, cart_vel, pole_angle, pole_vel]")
    print("  - 2 actions: Push Left (0) or Push Right (1)")
    print("  - Episode ends if pole falls or cart goes out of bounds")
    print("  - Reward: +1 for each timestep pole stays balanced")
    print("="*60 + "\n")

    # Create environment
    env = gym.make("CartPole-v1")

    # Load trained agent
    agent = PPOAgent(state_dim=4, action_dim=2, hidden_dim=128)
    agent.load(model_path)

    episode_lengths = []

    for ep in range(episodes):
        print(f"\nEpisode {ep + 1}/{episodes}")
        print("-" * 40)

        state, _ = env.reset()
        total_reward = 0
        steps = 0

        while steps < 500:
            steps += 1

            # Select action
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).to(agent.device)
                action_probs, state_value = agent.policy.forward(state_tensor)
                action = torch.argmax(action_probs).item()

            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward

            # Print every 10 steps
            if steps % 10 == 0 or terminated or truncated:
                print(f"  Step {steps:3d}: Cart Pos: {state[0]:6.3f} | "
                      f"Pole Angle: {state[2]:6.3f} | "
                      f"Action: {'LEFT ' if action == 0 else 'RIGHT'} | "
                      f"Value: {state_value.item():6.2f}")

            state = next_state

            if terminated or truncated:
                print(f"  Episode ended after {steps} steps")
                break

        episode_lengths.append(steps)
        print(f"  Total Reward: {total_reward:.2f}")

    env.close()

    print(f"\n{'='*60}")
    print(f"CartPole Performance Summary:")
    print(f"  Average Episode Length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f} steps")
    print(f"  Max Episode Length: {max(episode_lengths)} steps")
    print(f"  Min Episode Length: {min(episode_lengths)} steps")
    print("="*60 + "\n")


def show_training_curves():
    """
    Display training curves for both environments
    """
    print("\n" + "="*60)
    print("TRAINING CURVES")
    print("="*60)
    print("\nOpening training curve visualizations...")
    print("  - GridWorld: models/GridWorld/training_curve.png")
    print("  - CartPole: models/CartPole-v1/training_curve.png")
    print("="*60 + "\n")


def show_policy_visualizations():
    """
    Display policy visualizations
    """
    print("\n" + "="*60)
    print("POLICY VISUALIZATIONS")
    print("="*60)
    print("\nOpening policy visualizations...")
    print("  - GridWorld Trajectory: results/GridWorld_trajectory.png")
    print("  - CartPole Performance: results/CartPole-v1_episode.png")
    print("="*60 + "\n")


def explain_ppo_algorithm():
    """
    Print explanation of PPO algorithm
    """
    print("\n" + "="*60)
    print("PPO ALGORITHM EXPLANATION")
    print("="*60)
    print("""
PPO (Proximal Policy Optimization) is a policy gradient method that:

1. CLIPPED SURROGATE OBJECTIVE:
   L^CLIP(θ) = E[min(r_t(θ)A_t, clip(r_t(θ), 1-ε, 1+ε)A_t)]

   Where:
   - r_t(θ) = π_θ(a|s) / π_θ_old(a|s)  (probability ratio)
   - A_t = advantage estimate
   - ε = clipping parameter (typically 0.2)

2. KEY FEATURES:
   - Prevents large policy updates
   - More stable than vanilla policy gradient
   - Simpler than TRPO (no constraint optimization)
   - Works well with neural networks

3. ACTOR-CRITIC ARCHITECTURE:
   - Actor: Outputs action probabilities π(a|s)
   - Critic: Estimates state value V(s)
   - Shared feature extraction layers

4. TRAINING PROCESS:
   a) Collect trajectories with old policy
   b) Compute advantages: A = R - V(s)
   c) Update policy multiple times on collected data
   d) Clip probability ratios to prevent large changes
   e) Repeat until convergence

5. ADVANTAGES:
   - Sample efficient
   - Stable training
   - Good performance across many tasks
   - Easy to implement and tune
""")
    print("="*60 + "\n")


def main():
    """
    Main demo script for presentation
    """
    print("\n" + "="*70)
    print(" "*15 + "PPO IMPLEMENTATION DEMO")
    print(" "*10 + "Proximal Policy Optimization with Clipping")
    print("="*70)

    while True:
        print("\nDemo Options:")
        print("  1. Explain PPO Algorithm")
        print("  2. Show Training Curves")
        print("  3. Demo GridWorld Agent")
        print("  4. Demo CartPole Agent")
        print("  5. Show Policy Visualizations")
        print("  6. Run All Demos")
        print("  0. Exit")

        choice = input("\nSelect option (0-6): ").strip()

        if choice == '0':
            print("\nExiting demo. Thank you!")
            break
        elif choice == '1':
            explain_ppo_algorithm()
        elif choice == '2':
            show_training_curves()
        elif choice == '3':
            demo_gridworld()
        elif choice == '4':
            demo_cartpole()
        elif choice == '5':
            show_policy_visualizations()
        elif choice == '6':
            explain_ppo_algorithm()
            show_training_curves()
            demo_gridworld()
            demo_cartpole()
            show_policy_visualizations()
            print("\n" + "="*70)
            print("All demos completed!")
            print("="*70 + "\n")
        else:
            print("\nInvalid option. Please try again.")


if __name__ == "__main__":
    main()
