import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

class GridWorldEnv(gym.Env):
    """
    Simple GridWorld Environment
    - Agent (A) starts at top-left
    - Goal (G) is at bottom-right
    - Holes (H) give negative reward
    - Agent gets +10 for reaching goal, -5 for holes, -0.1 per step
    """

    def __init__(self, size=5):
        super(GridWorldEnv, self).__init__()

        self.size = size
        self.action_space = spaces.Discrete(4)  # Up, Down, Left, Right
        self.observation_space = spaces.Box(low=0, high=size-1, shape=(2,), dtype=np.float32)

        # Define holes (obstacles)
        self.holes = [(1, 1), (2, 2), (3, 1), (1, 3)]
        self.goal = (size-1, size-1)

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = np.array([0, 0], dtype=np.float32)
        self.steps = 0
        return self.agent_pos.copy(), {}

    def step(self, action):
        self.steps += 1

        # Move agent
        if action == 0:  # Up
            self.agent_pos[1] = max(0, self.agent_pos[1] - 1)
        elif action == 1:  # Down
            self.agent_pos[1] = min(self.size - 1, self.agent_pos[1] + 1)
        elif action == 2:  # Left
            self.agent_pos[0] = max(0, self.agent_pos[0] - 1)
        elif action == 3:  # Right
            self.agent_pos[0] = min(self.size - 1, self.agent_pos[0] + 1)

        # Calculate reward
        pos_tuple = tuple(self.agent_pos.astype(int))

        if pos_tuple == self.goal:
            reward = 10.0
            terminated = True
        elif pos_tuple in self.holes:
            reward = -5.0
            terminated = True
        else:
            reward = -0.1
            terminated = False

        # Truncate if too many steps
        truncated = self.steps >= 50

        return self.agent_pos.copy(), reward, terminated, truncated, {}

    def render(self, mode='human'):
        """Render the gridworld"""
        fig, ax = plt.subplots(figsize=(6, 6))

        # Draw grid
        for i in range(self.size + 1):
            ax.axhline(i, color='black', linewidth=1)
            ax.axvline(i, color='black', linewidth=1)

        # Draw holes
        for hole in self.holes:
            ax.add_patch(Rectangle(hole, 1, 1, color='red', alpha=0.5))
            ax.text(hole[0] + 0.5, hole[1] + 0.5, 'H',
                   ha='center', va='center', fontsize=20, color='white', weight='bold')

        # Draw goal
        ax.add_patch(Rectangle(self.goal, 1, 1, color='green', alpha=0.5))
        ax.text(self.goal[0] + 0.5, self.goal[1] + 0.5, 'G',
               ha='center', va='center', fontsize=20, color='white', weight='bold')

        # Draw agent
        agent_x, agent_y = self.agent_pos
        ax.add_patch(Rectangle((agent_x, agent_y), 1, 1, color='blue', alpha=0.7))
        ax.text(agent_x + 0.5, agent_y + 0.5, 'A',
               ha='center', va='center', fontsize=20, color='white', weight='bold')

        ax.set_xlim(0, self.size)
        ax.set_ylim(0, self.size)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        plt.title('GridWorld Environment')
        plt.tight_layout()

        return fig
