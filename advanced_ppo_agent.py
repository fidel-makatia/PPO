import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np
from collections import deque


class CNNActorCritic(nn.Module):
    """
    Advanced Actor-Critic Network with CNN for image-based observations
    Supports both image and vector inputs
    """

    def __init__(self, state_shape, action_dim, hidden_dim=512, use_cnn=False):
        super(CNNActorCritic, self).__init__()

        self.use_cnn = use_cnn

        if use_cnn:
            # CNN for image inputs (Atari games)
            # Assumes input shape is (C, H, W)
            self.cnn = nn.Sequential(
                nn.Conv2d(state_shape[0], 32, kernel_size=8, stride=4),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1),
                nn.ReLU(),
                nn.Flatten()
            )

            # Calculate CNN output size
            with torch.no_grad():
                dummy_input = torch.zeros(1, *state_shape)
                cnn_output_size = self.cnn(dummy_input).shape[1]

            # Shared dense layers
            self.shared = nn.Sequential(
                nn.Linear(cnn_output_size, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU()
            )
        else:
            # MLP for vector inputs
            state_dim = state_shape[0] if isinstance(state_shape, tuple) else state_shape
            self.shared = nn.Sequential(
                nn.Linear(state_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU()
            )
            hidden_dim = hidden_dim // 2

        # Actor head (policy)
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)
        )

        # Critic head (value function)
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, 1)
        )

        # Orthogonal initialization
        self.apply(self._init_weights)

    def _init_weights(self, module):
        """Initialize weights with orthogonal initialization"""
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def forward(self, state):
        if self.use_cnn:
            features = self.cnn(state)
            features = self.shared(features)
        else:
            features = self.shared(state)

        action_probs = self.actor(features)
        state_value = self.critic(features)

        return action_probs, state_value

    def act(self, state):
        """Sample an action from the policy"""
        action_probs, state_value = self.forward(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)

        return action.item(), action_logprob, state_value

    def evaluate(self, state, action):
        """Evaluate actions for PPO update"""
        action_probs, state_value = self.forward(state)
        dist = Categorical(action_probs)

        action_logprobs = dist.log_prob(action)
        dist_entropy = dist.entropy()

        return action_logprobs, state_value, dist_entropy


class RolloutBuffer:
    """
    Advanced rollout buffer with Generalized Advantage Estimation (GAE)
    """

    def __init__(self):
        self.states = []
        self.actions = []
        self.logprobs = []
        self.rewards = []
        self.is_terminals = []
        self.state_values = []

    def clear(self):
        del self.states[:]
        del self.actions[:]
        del self.logprobs[:]
        del self.rewards[:]
        del self.is_terminals[:]
        del self.state_values[:]

    def __len__(self):
        return len(self.states)


class AdvancedPPOAgent:
    """
    Advanced PPO Agent with:
    - Generalized Advantage Estimation (GAE)
    - Learning rate scheduling
    - Gradient clipping
    - Value function clipping
    - Early stopping
    - Entropy bonus scheduling
    - Reward normalization
    - Episode statistics tracking
    """

    def __init__(self, state_shape, action_dim,
                 lr_actor=3e-4, lr_critic=1e-3,
                 gamma=0.99, gae_lambda=0.95,
                 eps_clip=0.2, K_epochs=10,
                 hidden_dim=512, use_cnn=False,
                 max_grad_norm=0.5,
                 vf_coef=0.5, entropy_coef=0.01,
                 target_kl=0.01, normalize_advantage=True,
                 normalize_rewards=True, clip_value_loss=True):

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.max_grad_norm = max_grad_norm
        self.vf_coef = vf_coef
        self.entropy_coef = entropy_coef
        self.target_kl = target_kl
        self.normalize_advantage = normalize_advantage
        self.normalize_rewards = normalize_rewards
        self.clip_value_loss = clip_value_loss

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.policy = CNNActorCritic(state_shape, action_dim, hidden_dim, use_cnn).to(self.device)
        self.optimizer = optim.Adam([
            {'params': self.policy.actor.parameters(), 'lr': lr_actor},
            {'params': self.policy.critic.parameters(), 'lr': lr_critic}
        ])

        self.policy_old = CNNActorCritic(state_shape, action_dim, hidden_dim, use_cnn).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())

        self.MseLoss = nn.MSELoss()
        self.buffer = RolloutBuffer()

        # For reward normalization
        self.reward_mean = 0
        self.reward_std = 1
        self.reward_history = deque(maxlen=100)

        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=100, gamma=0.95)

        # Statistics
        self.update_count = 0
        self.episode_rewards = []
        self.episode_lengths = []

    def select_action(self, state):
        """Select action using old policy"""
        with torch.no_grad():
            if isinstance(state, np.ndarray):
                state = torch.FloatTensor(state).to(self.device)
            if len(state.shape) == 3:  # Image input, add batch dimension
                state = state.unsqueeze(0)

            action, action_logprob, state_value = self.policy_old.act(state)

        self.buffer.states.append(state)
        self.buffer.actions.append(action)
        self.buffer.logprobs.append(action_logprob)
        self.buffer.state_values.append(state_value)

        return action

    def compute_gae(self, rewards, values, dones, next_value):
        """
        Compute Generalized Advantage Estimation (GAE)
        This provides a better bias-variance tradeoff than Monte Carlo returns
        """
        advantages = []
        gae = 0

        values = values + [next_value]

        for step in reversed(range(len(rewards))):
            delta = rewards[step] + self.gamma * values[step + 1] * (1 - dones[step]) - values[step]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[step]) * gae
            advantages.insert(0, gae)

        return advantages

    def update(self):
        """Update policy using PPO with advanced features"""

        # Convert lists to tensors
        old_states = torch.squeeze(torch.stack(self.buffer.states, dim=0)).detach().to(self.device)
        old_actions = torch.tensor(self.buffer.actions, dtype=torch.long).to(self.device)
        old_logprobs = torch.squeeze(torch.stack(self.buffer.logprobs, dim=0)).detach().to(self.device)
        old_state_values = torch.squeeze(torch.stack(self.buffer.state_values, dim=0)).detach().to(self.device)

        # Compute advantages using GAE
        rewards = self.buffer.rewards
        dones = self.buffer.is_terminals

        # Reward normalization
        if self.normalize_rewards and len(self.reward_history) > 10:
            self.reward_mean = np.mean(self.reward_history)
            self.reward_std = np.std(self.reward_history) + 1e-8
            rewards = [(r - self.reward_mean) / self.reward_std for r in rewards]

        # Compute GAE advantages
        values_list = old_state_values.cpu().numpy().tolist()
        advantages = self.compute_gae(rewards, values_list, dones, 0)
        advantages = torch.tensor(advantages, dtype=torch.float32).to(self.device)

        # Compute returns
        returns = advantages + old_state_values

        # Normalize advantages
        if self.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Optimize policy for K epochs
        for epoch in range(self.K_epochs):
            # Evaluate old actions and values
            logprobs, state_values, dist_entropy = self.policy.evaluate(old_states, old_actions)

            state_values = torch.squeeze(state_values)

            # Calculate ratios
            ratios = torch.exp(logprobs - old_logprobs.detach())

            # Calculate KL divergence (for early stopping)
            with torch.no_grad():
                kl_div = ((ratios - 1) - torch.log(ratios)).mean()

            # Early stopping if KL divergence is too high
            if kl_div > self.target_kl:
                print(f"  Early stopping at epoch {epoch} due to high KL divergence: {kl_div:.4f}")
                break

            # Surrogate loss (clipped objective)
            surr1 = ratios * advantages
            surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages

            # Policy loss
            policy_loss = -torch.min(surr1, surr2)

            # Value loss with optional clipping
            if self.clip_value_loss:
                value_pred_clipped = old_state_values + torch.clamp(
                    state_values - old_state_values, -self.eps_clip, self.eps_clip
                )
                value_loss_1 = self.MseLoss(state_values, returns)
                value_loss_2 = self.MseLoss(value_pred_clipped, returns)
                value_loss = torch.max(value_loss_1, value_loss_2)
            else:
                value_loss = self.MseLoss(state_values, returns)

            # Total loss
            loss = policy_loss.mean() + self.vf_coef * value_loss - self.entropy_coef * dist_entropy.mean()

            # Gradient descent
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)

            self.optimizer.step()

        # Learning rate scheduling
        self.scheduler.step()

        # Copy new weights into old policy
        self.policy_old.load_state_dict(self.policy.state_dict())

        # Clear buffer
        self.buffer.clear()

        self.update_count += 1

        # Return statistics
        return {
            'policy_loss': policy_loss.mean().item(),
            'value_loss': value_loss.item(),
            'entropy': dist_entropy.mean().item(),
            'kl_div': kl_div.item(),
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }

    def save(self, checkpoint_path):
        torch.save({
            'policy_state_dict': self.policy_old.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'reward_mean': self.reward_mean,
            'reward_std': self.reward_std,
        }, checkpoint_path)

    def load(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.policy_old.load_state_dict(checkpoint['policy_state_dict'])
        self.policy.load_state_dict(checkpoint['policy_state_dict'])
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if 'reward_mean' in checkpoint:
            self.reward_mean = checkpoint['reward_mean']
            self.reward_std = checkpoint['reward_std']
