import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
import matplotlib.animation as animation
from PIL import Image
import io


class AdvancedGridWorldEnv(gym.Env):
    """
    Advanced GridWorld Environment with:
    - Multiple goal types (small rewards, large rewards)
    - Moving enemies that chase the agent
    - Keys and locked doors
    - Collectible coins for bonus score
    - Time limit pressure
    - Partial observability option
    """

    def __init__(self, size=10, num_enemies=2, num_coins=5, max_steps=200):
        super(AdvancedGridWorldEnv, self).__init__()

        self.size = size
        self.num_enemies = num_enemies
        self.num_coins = num_coins
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(4)  # Up, Down, Left, Right
        self.observation_space = spaces.Box(low=0, high=size-1,
                                           shape=(2 + 2*num_enemies + 2*num_coins + 3,),
                                           dtype=np.float32)

        # Define static environment elements
        self.walls = self._generate_walls()
        self.holes = self._generate_holes()
        self.locked_door = (size // 2, size // 2)
        self.key_pos = (1, size - 2)
        self.small_goals = [(size - 2, 1), (1, 1)]  # +5 reward each
        self.final_goal = (size - 1, size - 1)  # +50 reward

        self.reset()

    def _generate_walls(self):
        """Generate wall positions"""
        walls = []
        size = self.size

        # Create a maze-like structure
        # Vertical walls
        for i in range(2, size - 2, 3):
            for j in range(1, size - 1, 2):
                walls.append((i, j))

        # Horizontal walls
        for i in range(1, size - 1, 2):
            for j in range(2, size - 2, 3):
                walls.append((i, j))

        return walls

    def _generate_holes(self):
        """Generate hole positions (lava pits)"""
        holes = []
        size = self.size

        # Scattered holes
        np.random.seed(42)  # For reproducibility
        for _ in range(size // 2):
            while True:
                pos = (np.random.randint(2, size-2), np.random.randint(2, size-2))
                if (pos not in self.walls and
                    pos != (0, 0) and
                    pos != (size-1, size-1)):
                    holes.append(pos)
                    break

        return holes

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Agent starts at top-left
        self.agent_pos = np.array([0, 0], dtype=np.float32)

        # Initialize enemies at random positions
        self.enemy_positions = []
        for _ in range(self.num_enemies):
            while True:
                enemy_pos = np.array([
                    np.random.randint(self.size // 2, self.size),
                    np.random.randint(self.size // 2, self.size)
                ], dtype=np.float32)
                if not self._is_collision(enemy_pos):
                    self.enemy_positions.append(enemy_pos)
                    break

        # Initialize coins at random positions
        self.coin_positions = []
        self.coins_collected = np.zeros(self.num_coins, dtype=bool)
        for _ in range(self.num_coins):
            while True:
                coin_pos = np.array([
                    np.random.randint(1, self.size - 1),
                    np.random.randint(1, self.size - 1)
                ], dtype=np.float32)
                if not self._is_collision(coin_pos):
                    self.coin_positions.append(coin_pos)
                    break

        self.has_key = False
        self.door_unlocked = False
        self.small_goals_collected = [False, False]
        self.steps = 0
        self.total_score = 0
        self.episode_history = []

        return self._get_obs(), {}

    def _is_collision(self, pos):
        """Check if position collides with walls or other obstacles"""
        pos_tuple = tuple(pos.astype(int))

        if pos_tuple in self.walls:
            return True
        if pos_tuple == self.locked_door and not self.door_unlocked:
            return True

        return False

    def _get_obs(self):
        """
        Get observation vector:
        - Agent position (2)
        - Enemy positions (2 * num_enemies)
        - Coin positions (2 * num_coins)
        - Has key (1)
        - Door unlocked (1)
        - Steps remaining ratio (1)
        """
        obs = list(self.agent_pos)

        # Add enemy positions
        for enemy_pos in self.enemy_positions:
            obs.extend(enemy_pos)

        # Add coin positions (or zeros if collected)
        for i, coin_pos in enumerate(self.coin_positions):
            if not self.coins_collected[i]:
                obs.extend(coin_pos)
            else:
                obs.extend([0, 0])

        # Add flags
        obs.append(float(self.has_key))
        obs.append(float(self.door_unlocked))
        obs.append((self.max_steps - self.steps) / self.max_steps)

        return np.array(obs, dtype=np.float32)

    def _move_enemies(self):
        """Enemies move towards the agent"""
        for i, enemy_pos in enumerate(self.enemy_positions):
            # Simple chase behavior
            diff = self.agent_pos - enemy_pos

            # Move in the direction of largest difference
            if abs(diff[0]) > abs(diff[1]):
                # Move horizontally
                move = np.array([np.sign(diff[0]), 0], dtype=np.float32)
            else:
                # Move vertically
                move = np.array([0, np.sign(diff[1])], dtype=np.float32)

            new_pos = enemy_pos + move
            new_pos = np.clip(new_pos, 0, self.size - 1)

            # Only move if not collision
            if not self._is_collision(new_pos):
                self.enemy_positions[i] = new_pos

    def step(self, action):
        self.steps += 1

        # Save state for rendering
        old_pos = self.agent_pos.copy()

        # Move agent
        if action == 0:  # Up
            new_pos = self.agent_pos + np.array([0, -1])
        elif action == 1:  # Down
            new_pos = self.agent_pos + np.array([0, 1])
        elif action == 2:  # Left
            new_pos = self.agent_pos + np.array([-1, 0])
        elif action == 3:  # Right
            new_pos = self.agent_pos + np.array([1, 0])

        # Clip to bounds
        new_pos = np.clip(new_pos, 0, self.size - 1)

        # Check for collision
        if not self._is_collision(new_pos):
            self.agent_pos = new_pos

        pos_tuple = tuple(self.agent_pos.astype(int))

        # Calculate reward
        reward = -0.01  # Small penalty for each step
        terminated = False

        # Check for holes
        if pos_tuple in self.holes:
            reward = -10.0
            terminated = True
            self.total_score += reward
            self.episode_history.append({
                'step': self.steps,
                'pos': self.agent_pos.copy(),
                'action': action,
                'reward': reward,
                'event': 'fell_in_hole'
            })

        # Check for key
        elif pos_tuple == tuple(np.array(self.key_pos, dtype=int)) and not self.has_key:
            self.has_key = True
            reward = 2.0
            self.total_score += reward
            self.episode_history.append({
                'step': self.steps,
                'pos': self.agent_pos.copy(),
                'action': action,
                'reward': reward,
                'event': 'collected_key'
            })

        # Check for door unlocking
        elif pos_tuple == self.locked_door and self.has_key and not self.door_unlocked:
            self.door_unlocked = True
            reward = 5.0
            self.total_score += reward
            self.episode_history.append({
                'step': self.steps,
                'pos': self.agent_pos.copy(),
                'action': action,
                'reward': reward,
                'event': 'unlocked_door'
            })

        # Check for small goals
        for i, goal_pos in enumerate(self.small_goals):
            if pos_tuple == tuple(np.array(goal_pos, dtype=int)) and not self.small_goals_collected[i]:
                self.small_goals_collected[i] = True
                reward = 5.0
                self.total_score += reward
                self.episode_history.append({
                    'step': self.steps,
                    'pos': self.agent_pos.copy(),
                    'action': action,
                    'reward': reward,
                    'event': f'small_goal_{i}'
                })

        # Check for final goal
        if pos_tuple == self.final_goal:
            reward = 50.0
            # Bonus for remaining time
            time_bonus = (self.max_steps - self.steps) * 0.1
            reward += time_bonus
            terminated = True
            self.total_score += reward
            self.episode_history.append({
                'step': self.steps,
                'pos': self.agent_pos.copy(),
                'action': action,
                'reward': reward,
                'event': 'reached_final_goal'
            })

        # Check for coins
        for i, coin_pos in enumerate(self.coin_positions):
            if (pos_tuple == tuple(coin_pos.astype(int)) and
                not self.coins_collected[i]):
                self.coins_collected[i] = True
                reward += 1.0
                self.total_score += 1.0
                self.episode_history.append({
                    'step': self.steps,
                    'pos': self.agent_pos.copy(),
                    'action': action,
                    'reward': reward,
                    'event': f'collected_coin_{i}'
                })

        # Move enemies
        self._move_enemies()

        # Check for enemy collision
        for enemy_pos in self.enemy_positions:
            if np.array_equal(self.agent_pos, enemy_pos):
                reward = -15.0
                terminated = True
                self.total_score += reward
                self.episode_history.append({
                    'step': self.steps,
                    'pos': self.agent_pos.copy(),
                    'action': action,
                    'reward': reward,
                    'event': 'caught_by_enemy'
                })
                break

        # Time limit
        truncated = self.steps >= self.max_steps

        if truncated:
            self.episode_history.append({
                'step': self.steps,
                'pos': self.agent_pos.copy(),
                'action': action,
                'reward': reward,
                'event': 'timeout'
            })

        return self._get_obs(), reward, terminated, truncated, {'score': self.total_score}

    def render(self):
        """Render the gridworld"""
        fig, ax = plt.subplots(figsize=(10, 10))

        # Draw grid
        for i in range(self.size + 1):
            ax.axhline(i, color='gray', linewidth=0.5)
            ax.axvline(i, color='gray', linewidth=0.5)

        # Draw walls
        for wall in self.walls:
            ax.add_patch(Rectangle(wall, 1, 1, color='black', alpha=0.8))

        # Draw holes
        for hole in self.holes:
            ax.add_patch(Rectangle(hole, 1, 1, color='red', alpha=0.6))
            ax.text(hole[0] + 0.5, hole[1] + 0.5, 'X',
                   ha='center', va='center', fontsize=16, color='white', weight='bold')

        # Draw locked door
        if not self.door_unlocked:
            ax.add_patch(Rectangle(self.locked_door, 1, 1, color='brown', alpha=0.7))
            ax.text(self.locked_door[0] + 0.5, self.locked_door[1] + 0.5, '🚪',
                   ha='center', va='center', fontsize=20)

        # Draw key
        if not self.has_key:
            ax.add_patch(Rectangle(self.key_pos, 1, 1, color='gold', alpha=0.3))
            ax.text(self.key_pos[0] + 0.5, self.key_pos[1] + 0.5, '🔑',
                   ha='center', va='center', fontsize=20)

        # Draw small goals
        for i, goal_pos in enumerate(self.small_goals):
            if not self.small_goals_collected[i]:
                ax.add_patch(Rectangle(goal_pos, 1, 1, color='lightgreen', alpha=0.4))
                ax.text(goal_pos[0] + 0.5, goal_pos[1] + 0.5, '⭐',
                       ha='center', va='center', fontsize=16)

        # Draw final goal
        ax.add_patch(Rectangle(self.final_goal, 1, 1, color='green', alpha=0.5))
        ax.text(self.final_goal[0] + 0.5, self.final_goal[1] + 0.5, '🏆',
               ha='center', va='center', fontsize=20)

        # Draw coins
        for i, coin_pos in enumerate(self.coin_positions):
            if not self.coins_collected[i]:
                circle = Circle((coin_pos[0] + 0.5, coin_pos[1] + 0.5), 0.3,
                              color='gold', alpha=0.7)
                ax.add_patch(circle)

        # Draw enemies
        for enemy_pos in self.enemy_positions:
            ax.add_patch(Rectangle(enemy_pos, 1, 1, color='purple', alpha=0.6))
            ax.text(enemy_pos[0] + 0.5, enemy_pos[1] + 0.5, '👾',
                   ha='center', va='center', fontsize=20)

        # Draw agent
        agent_x, agent_y = self.agent_pos
        ax.add_patch(Rectangle((agent_x, agent_y), 1, 1, color='blue', alpha=0.8))
        ax.text(agent_x + 0.5, agent_y + 0.5, '🤖',
               ha='center', va='center', fontsize=20)

        # Add info text
        info_text = f'Score: {self.total_score:.1f} | Steps: {self.steps}/{self.max_steps}'
        if self.has_key:
            info_text += ' | Has Key ✓'
        if self.door_unlocked:
            info_text += ' | Door Unlocked ✓'
        info_text += f' | Coins: {sum(self.coins_collected)}/{self.num_coins}'

        ax.text(self.size / 2, -0.5, info_text,
               ha='center', va='top', fontsize=12, weight='bold')

        ax.set_xlim(0, self.size)
        ax.set_ylim(0, self.size)
        ax.set_aspect('equal')
        ax.invert_yaxis()
        ax.set_title('Advanced GridWorld Environment', fontsize=16, weight='bold')
        plt.tight_layout()

        return fig
