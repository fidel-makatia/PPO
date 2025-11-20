"""
Generate CartPole visualization using matplotlib animation (no pygame needed)
Creates visualization directly from state observations without needing gym rendering
"""
import gymnasium as gym
from stable_baselines3 import PPO
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, Circle
import os


def create_cartpole_visualization():
    print("Loading trained PPO model...")
    model = PPO.load("models/CartPole-v1-SB3/ppo_cartpole")

    # Create environment without rendering
    env = gym.make("CartPole-v1")

    print("Recording episodes...")
    all_states = []
    all_rewards = []
    episode_boundaries = []

    num_episodes = 5
    total_steps = 0

    for episode in range(num_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False
        step = 0
        episode_states = []

        print(f"\nEpisode {episode + 1}:")

        while not done and step < 500:
            # Get action from trained model
            action, _ = model.predict(obs, deterministic=True)

            # Save state before taking action
            episode_states.append({
                'cart_pos': obs[0],
                'cart_vel': obs[1],
                'pole_angle': obs[2],
                'pole_vel': obs[3],
                'episode': episode + 1,
                'step': step,
                'reward': episode_reward
            })

            # Take action in environment
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            step += 1

        print(f"  Finished: {step} steps, score {episode_reward:.0f}")
        all_states.extend(episode_states)
        all_rewards.append(episode_reward)
        episode_boundaries.append(len(all_states))
        total_steps += step

    env.close()

    print(f"\nTotal steps recorded: {len(all_states)}")
    print(f"Average reward: {np.mean(all_rewards):.2f}")

    # Create animation
    print("\nCreating matplotlib animation...")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    fig.suptitle('PPO CartPole Agent Performance', fontsize=16, fontweight='bold')

    # Setup cart-pole visualization
    ax1.set_xlim(-2.5, 2.5)
    ax1.set_ylim(-0.5, 2.5)
    ax1.set_aspect('equal')
    ax1.set_title('Cart-Pole Simulation', fontsize=14)
    ax1.axhline(y=0, color='brown', linewidth=3)
    ax1.grid(True, alpha=0.3)

    # Create cart and pole objects
    cart_width = 0.4
    cart_height = 0.2
    cart = Rectangle((-cart_width/2, 0), cart_width, cart_height,
                     fc='blue', ec='black', linewidth=2)
    ax1.add_patch(cart)

    pole_length = 1.0
    pole_line, = ax1.plot([], [], 'r-', linewidth=6)
    pole_end = Circle((0, 0), 0.08, fc='red', ec='black', linewidth=2)
    ax1.add_patch(pole_end)

    # Info text
    info_text = ax1.text(0.02, 0.95, '', transform=ax1.transAxes,
                         fontsize=12, verticalalignment='top',
                         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

    # Setup metrics plot
    ax2.set_xlim(0, len(all_states))
    ax2.set_ylim(-20, 20)
    ax2.set_xlabel('Step', fontsize=12)
    ax2.set_ylabel('Value', fontsize=12)
    ax2.set_title('State Variables Over Time', fontsize=14)
    ax2.grid(True, alpha=0.3)

    cart_pos_line, = ax2.plot([], [], 'b-', label='Cart Position', linewidth=2)
    pole_angle_line, = ax2.plot([], [], 'r-', label='Pole Angle (×10)', linewidth=2)
    ax2.legend(loc='upper right')

    # Add episode boundaries to metrics plot
    for boundary in episode_boundaries[:-1]:
        ax2.axvline(x=boundary, color='green', linestyle='--', alpha=0.5, linewidth=1)

    # Animation data
    cart_positions = []
    pole_angles = []

    def init():
        cart.set_xy((-cart_width/2, 0))
        pole_line.set_data([], [])
        pole_end.center = (0, 0)
        cart_pos_line.set_data([], [])
        pole_angle_line.set_data([], [])
        info_text.set_text('')
        return cart, pole_line, pole_end, cart_pos_line, pole_angle_line, info_text

    def animate(i):
        if i >= len(all_states):
            return cart, pole_line, pole_end, cart_pos_line, pole_angle_line, info_text

        state = all_states[i]
        cart_pos = state['cart_pos']
        pole_angle = state['pole_angle']

        # Update cart position
        cart.set_xy((cart_pos - cart_width/2, 0))

        # Update pole
        pole_x = [cart_pos, cart_pos + pole_length * np.sin(pole_angle)]
        pole_y = [cart_height, cart_height + pole_length * np.cos(pole_angle)]
        pole_line.set_data(pole_x, pole_y)
        pole_end.center = (pole_x[1], pole_y[1])

        # Update info text
        info_text.set_text(
            f"Episode {state['episode']}/5\n"
            f"Step: {state['step']}\n"
            f"Score: {state['reward']:.0f}\n"
            f"Cart Position: {cart_pos:.2f}\n"
            f"Pole Angle: {pole_angle:.2f} rad"
        )

        # Update metrics plot
        cart_positions.append(cart_pos)
        pole_angles.append(pole_angle * 10)  # Scale for visibility

        cart_pos_line.set_data(range(len(cart_positions)), cart_positions)
        pole_angle_line.set_data(range(len(pole_angles)), pole_angles)

        return cart, pole_line, pole_end, cart_pos_line, pole_angle_line, info_text

    # Create animation
    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                   frames=len(all_states), interval=20,
                                   blit=True, repeat=True)

    # Save animation
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)
    output_path = f"{output_dir}/ppo_cartpole_demo.mp4"

    print(f"\nSaving animation to: {output_path}")
    print("This may take a minute...")

    try:
        # Try to save as MP4 using Pillow writer
        # Note: We're saving as GIF since ffmpeg binary is not available
        # GIF works well for presentations
        output_path_gif = f"{output_dir}/ppo_cartpole_demo.gif"
        anim.save(output_path_gif, writer='pillow', fps=20)
        print(f"Animation saved successfully to {output_path_gif}!")
        print(f"Duration: {len(all_states)/30:.1f} seconds")
        print(f"Total frames: {len(all_states)}")
        output_path = output_path_gif
    except Exception as e:
        print(f"Error saving animation: {e}")

    plt.close()

    return output_path


if __name__ == "__main__":
    create_cartpole_visualization()
