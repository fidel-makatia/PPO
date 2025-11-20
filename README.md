# PPO (Proximal Policy Optimization) Implementation

A complete implementation of PPO with clipping for reinforcement learning, featuring two environments for demonstration.

## Overview

This project implements **PPO (Proximal Policy Optimization)** with the clipped objective function, trained on:
1. **GridWorld** - A custom 5x5 grid environment where the agent learns to navigate from start to goal while avoiding holes
2. **CartPole-v1** - A classic control environment from OpenAI Gymnasium

## PPO Algorithm

PPO uses a clipped surrogate objective to ensure stable policy updates:

```
L^CLIP(θ) = E[min(r_t(θ)A_t, clip(r_t(θ), 1-ε, 1+ε)A_t)]
```

Where:
- `r_t(θ)` is the probability ratio between new and old policies
- `A_t` is the advantage estimate
- `ε` is the clipping parameter (default: 0.2)

### Key Features
- **Clipped objective** prevents large policy updates
- **Actor-Critic architecture** with shared features
- **Generalized Advantage Estimation (GAE)** for variance reduction
- **Multiple epochs** of mini-batch updates per trajectory

## Project Structure

```
PPO/
├── ppo_agent.py         # PPO agent implementation
├── gridworld_env.py     # Custom GridWorld environment
├── train.py             # Training script for both environments
├── test_policy.py       # Testing and visualization script
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the Agents

Train PPO agents on both environments (optimized for GPU):

```bash
python train.py
```

This will:
- Train on GridWorld for 500 episodes
- Train on CartPole-v1 for 500 episodes
- Save models to `./models/` directory
- Generate training curves as PNG files

Training on GPU (96GB VRAM) is automatically detected and utilized.

### 2. Test the Trained Policies

Evaluate the trained agents and create visualizations:

```bash
python test_policy.py
```

This will:
- Run 5 test episodes for each environment
- Display performance statistics
- Generate trajectory visualizations in `./results/` directory

## Environments

### GridWorld (Custom)
- **State space**: 2D coordinates (x, y)
- **Action space**: 4 discrete actions (Up, Down, Left, Right)
- **Rewards**:
  - +10 for reaching goal (G)
  - -5 for falling in holes (H)
  - -0.1 per step (encourages efficiency)
- **Episodes terminate** when reaching goal or hole

Layout:
```
A . . . .
. H . H .
. . H . .
. H . . .
. . . . G
```

### CartPole-v1 (Classic)
- **State space**: 4D (cart position, cart velocity, pole angle, pole angular velocity)
- **Action space**: 2 discrete actions (Push Left, Push Right)
- **Goal**: Balance the pole upright on a moving cart
- **Episodes terminate** when pole falls or cart moves out of bounds

## Hyperparameters

### PPO Agent
- **Learning rate (actor)**: 3e-4
- **Learning rate (critic)**: 1e-3
- **Gamma (discount factor)**: 0.99
- **Epsilon clip**: 0.2
- **K epochs**: 4
- **Hidden dimension**: 128

### Training
- **GridWorld**:
  - Max episodes: 500
  - Max timesteps per episode: 100
  - Update frequency: Every 1000 timesteps

- **CartPole**:
  - Max episodes: 500
  - Max timesteps per episode: 500
  - Update frequency: Every 2000 timesteps

## Results

After training, you'll find:
- `models/GridWorld/best_model.pth` - Best GridWorld policy
- `models/CartPole-v1/best_model.pth` - Best CartPole policy
- `models/*/training_curve.png` - Training progress plots
- `results/*_trajectory.png` - Episode visualizations

## For Your Presentation

### Key Points to Highlight

1. **PPO vs Other Methods**:
   - More stable than vanilla policy gradient
   - Simpler than TRPO (no KL constraint)
   - Clips policy updates to prevent catastrophic changes

2. **Clipping Mechanism**:
   - Prevents the policy ratio from deviating too far from 1.0
   - Ensures conservative policy updates
   - Balances exploration vs exploitation

3. **Actor-Critic Architecture**:
   - Actor outputs action probabilities (policy)
   - Critic estimates state value (baseline for advantages)
   - Shared feature extraction layers

4. **Training Process**:
   - Collect trajectories with old policy
   - Compute advantages using rewards and values
   - Update policy multiple times on collected data
   - Repeat until convergence

### Demo During Presentation

1. Show the training curves to demonstrate learning progress
2. Run `test_policy.py` to show the trained agents in action
3. Display the GridWorld trajectory to show learned behavior
4. Discuss how the agent learned to avoid holes and reach the goal
5. Show CartPole balancing performance

## Code Highlights

### PPO Clipped Objective (ppo_agent.py:120-125)
```python
ratios = torch.exp(logprobs - old_logprobs.detach())
surr1 = ratios * advantages
surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * advantages
loss = -torch.min(surr1, surr2) + 0.5 * self.MseLoss(state_values, rewards) - 0.01 * dist_entropy
```

This is the core of PPO - the clipping prevents large policy updates!

## References

- [Proximal Policy Optimization Algorithms (Schulman et al., 2017)](https://arxiv.org/abs/1707.06347)
- [OpenAI Spinning Up in Deep RL](https://spinningup.openai.com/en/latest/algorithms/ppo.html)

## GPU Utilization

The implementation automatically uses CUDA when available. With your 96GB VRAM GPU:
- Training is significantly faster than CPU
- Can increase batch sizes if needed
- Can train multiple agents in parallel

Current settings are conservative to allow other processes to run simultaneously.

## License

MIT License - Feel free to use for your presentation and further experimentation!
# PPO
