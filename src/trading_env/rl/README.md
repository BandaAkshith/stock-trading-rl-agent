# RL Agents Module

This module provides implementations of various reinforcement learning agents specifically designed for trading environments.

## Overview

The RL module includes:

- **Common Agent Interface**: Abstract base class for all RL agents
- **DQN Agent**: Deep Q-Network with experience replay and epsilon-greedy exploration
- **PPO Agent**: Proximal Policy Optimization with clipped objective
- **Actor-Critic Agent**: Policy gradient with value function baseline
- **Utilities**: Replay buffers, normalization, and exploration strategies

## Architecture

### Core Components

1. **Agent Interface** (`agent.py`)
   - Abstract base class defining the common interface
   - Required methods: `act()`, `update()`, `save()`, `load()`

2. **Replay Buffers** (`replay_buffer.py`)
   - `ReplayBuffer`: Basic experience replay
   - `PrioritizedReplayBuffer`: Prioritized experience replay with importance sampling

3. **Normalization** (`normalization.py`)
   - `ObservationNormalizer`: Running statistics for observation normalization
   - `RewardNormalizer`: Running statistics for reward normalization

4. **Exploration** (`exploration.py`)
   - `EpsilonGreedy`: Epsilon-greedy exploration for discrete actions
   - `OrnsteinUhlenbeckNoise`: OU noise for continuous actions

### Agent Implementations

#### DQN Agent
- Uses Deep Q-Networks for Q-value approximation
- Supports Double DQN and Dueling architectures
- Experience replay with optional prioritization
- Epsilon-greedy exploration with linear decay

#### PPO Agent
- Implements Proximal Policy Optimization
- Supports both discrete and continuous action spaces
- GAE (Generalized Advantage Estimation) for variance reduction
- Clipped objective for stable policy updates

#### Actor-Critic Agent
- Policy gradient with value function baseline
- Supports both discrete and continuous action spaces
- Entropy regularization for exploration
- OU noise for continuous action exploration

## Usage Examples

### Basic Usage

```python
import numpy as np
from trading_env.trading_environment import TradingEnvironment
from trading_env.rl import DQNAgent, PPOAgent, ActorCriticAgent

# Create environment
env = TradingEnvironment(data, config)

# Get environment dimensions
obs_dim = env.observation_space.shape[0]
action_dim = env.action_space.n  # For discrete actions

# Create DQN agent
dqn_config = {
    "obs_dim": obs_dim,
    "action_dim": action_dim,
    "lr": 0.001,
    "gamma": 0.99,
    "hidden_dims": [128, 128],
}
agent = DQNAgent(dqn_config)

# Training loop
obs, info = env.reset()
done = False

while not done:
    action = agent.act(obs)
    next_obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated
    
    experience = {
        "obs": obs,
        "action": action,
        "reward": reward,
        "next_obs": next_obs,
        "done": done,
    }
    
    metrics = agent.update(experience)
    obs = next_obs
```

### Continuous Actions

```python
# Environment with continuous actions
env_config["action_space"] = {"type": "continuous"}
env = TradingEnvironment(data, env_config)

# PPO for continuous actions
ppo_config = {
    "obs_dim": obs_dim,
    "action_dim": 1,  # Single continuous action
    "discrete": False,
    "lr": 0.0003,
    "hidden_dims": [128, 128],
}
agent = PPOAgent(ppo_config)
```

### Using Configuration Files

```python
import yaml

# Load configuration
with open("configs/dqn_config.yaml", "r") as f:
    config = yaml.safe_load(f)

# Create agent with configuration
agent = DQNAgent(config)
```

## Configuration Files

Default hyperparameter configurations are provided:

- `configs/dqn_config.yaml`: DQN agent configuration
- `configs/ppo_config.yaml`: PPO agent configuration  
- `configs/actor_critic_config.yaml`: Actor-Critic agent configuration

## Testing

### Smoke Tests

Run the smoke tests to verify basic functionality:

```bash
python smoke_test_rl.py
```

### Unit Tests

Run the full test suite (requires dependencies):

```bash
python -m pytest tests/test_rl_agents.py -v
```

## Training Script

A convenient training script is provided:

```bash
# Train DQN agent
python train_rl_agent.py --agent dqn --config configs/dqn_config.yaml --episodes 100

# Train PPO agent
python train_rl_agent.py --agent ppo --config configs/ppo_config.yaml --episodes 100

# Train Actor-Critic agent
python train_rl_agent.py --agent actor_critic --config configs/actor_critic_config.yaml --episodes 100
```

## Dependencies

The RL module requires the following dependencies:

- `torch>=2.0.0`: PyTorch for neural networks
- `numpy>=1.24.0`: Numerical operations
- `gymnasium>=0.29.0`: RL environment interface

## Features

### Supported Action Spaces

- **Discrete**: Hold/Buy/Sell actions (default)
- **Continuous**: Bounded continuous actions [-1, 1]

### Exploration Strategies

- **Epsilon-Greedy**: Linear decay from high to low exploration
- **Ornstein-Uhlenbeck Noise**: Temporally correlated noise for continuous actions

### Experience Replay

- **Basic Replay**: Uniform sampling from experience buffer
- **Prioritized Replay**: Importance sampling based on TD error

### Normalization

- **Observation Normalization**: Running mean and variance
- **Reward Normalization**: Running statistics for stable training

### Model Persistence

- **Save/Load**: Complete model state including optimizer
- **Checkpointing**: Training progress can be saved and resumed

## Best Practices

1. **Hyperparameter Tuning**: Start with default configs and tune for your specific use case
2. **Reward Shaping**: Use risk-adjusted rewards for more stable training
3. **Evaluation**: Use deterministic actions during evaluation
4. **Portfolio Mode**: Configure environment for multi-asset trading
5. **Regularization**: Use appropriate entropy coefficients for exploration

## Architecture Notes

- All agents are compatible with the Gymnasium API
- Modular design allows easy extension and customization
- Efficient implementation with vectorized operations
- Memory-efficient replay buffers with configurable capacity
- Gradient clipping for stable training

## Future Enhancements

- Multi-agent support for competitive trading
- Curriculum learning for complex strategies
- Meta-learning for快速 adaptation
- Advanced exploration strategies
- Distributed training support