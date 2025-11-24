import pytest
import pandas as pd
import numpy as np
import torch
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trading_env.trading_environment import TradingEnvironment
from trading_env.data_ingestion import DataIngestion
from trading_env.rl import DQNAgent, PPOAgent, ActorCriticAgent


@pytest.fixture
def sample_data():
    """Generate sample OHLCV data for testing."""
    dates = pd.date_range(start="2023-01-01", periods=100, freq="D")
    np.random.seed(42)
    
    # Generate realistic price data
    returns = np.random.randn(100) * 0.02  # 2% daily volatility
    prices = 100 * np.exp(np.cumsum(returns))
    
    data = pd.DataFrame({
        "Open": prices * (1 + np.random.randn(100) * 0.005),
        "High": prices * (1 + np.abs(np.random.randn(100)) * 0.01),
        "Low": prices * (1 - np.abs(np.random.randn(100)) * 0.01),
        "Close": prices,
        "Volume": np.random.randint(1000000, 5000000, 100),
    }, index=dates)
    
    # Add some basic technical indicators
    data["SMA_20"] = data["Close"].rolling(window=20).mean()
    data["RSI"] = 50 + np.random.randn(100) * 10
    data["returns"] = data["Close"].pct_change()
    
    data = data.fillna(0)
    return data


@pytest.fixture
def env_config():
    """Basic environment configuration for testing."""
    config = {
        "initial_balance": 10000.0,
        "transaction_cost": 0.001,
        "slippage": 0.0005,
        "max_position_size": 1.0,
        "max_leverage": 1.0,
        "allow_short": False,
        "action_space": {"type": "discrete", "discrete_actions": 3},
        "reward": {"type": "pnl", "normalize": True},
        "episode": {"max_steps": 50, "random_start": False},
        "observation": {"include_portfolio_state": True, "normalize_prices": True},
        "risk_management": {"max_drawdown_limit": 0.5},
    }
    return config


@pytest.fixture
def trading_env(sample_data, env_config):
    """Create a trading environment for testing."""
    env = TradingEnvironment(sample_data, env_config)
    return env


@pytest.fixture
def dqn_config(trading_env):
    """DQN agent configuration for testing."""
    obs_dim = trading_env.observation_space.shape[0]
    action_dim = trading_env.action_space.n
    
    config = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "hidden_dims": [64, 64],  # Smaller for faster testing
        "lr": 0.001,
        "gamma": 0.99,
        "tau": 0.005,
        "batch_size": 32,
        "buffer_size": 1000,
        "update_target_every": 100,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 500,
        "use_prioritized": False,
    }
    return config


@pytest.fixture
def ppo_config(trading_env):
    """PPO agent configuration for testing."""
    obs_dim = trading_env.observation_space.shape[0]
    action_dim = trading_env.action_space.n
    
    config = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "discrete": True,
        "hidden_dims": [64, 64],  # Smaller for faster testing
        "lr": 0.0003,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "clip_epsilon": 0.2,
        "entropy_coef": 0.01,
        "value_coef": 0.5,
        "max_grad_norm": 0.5,
        "batch_size": 256,
        "minibatch_size": 32,
        "ppo_epochs": 4,
        "update_epochs": 2,
    }
    return config


@pytest.fixture
def actor_critic_config(trading_env):
    """Actor-Critic agent configuration for testing."""
    obs_dim = trading_env.observation_space.shape[0]
    action_dim = trading_env.action_space.n
    
    config = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "discrete": True,
        "hidden_dims": [64, 64],  # Smaller for faster testing
        "lr": 0.0003,
        "gamma": 0.99,
        "entropy_coef": 0.01,
        "value_coef": 0.5,
        "max_grad_norm": 0.5,
        "batch_size": 128,
        "noise_theta": 0.15,
        "noise_sigma": 0.2,
        "noise_dt": 0.01,
    }
    return config


def test_dqn_smoke_test(trading_env, dqn_config):
    """Test that DQN agent can run for a few episodes without crashing."""
    agent = DQNAgent(dqn_config)
    
    # Run a few episodes
    for episode in range(3):
        obs, info = trading_env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, info = trading_env.step(action)
            done = terminated or truncated
            
            experience = {
                "obs": obs,
                "action": action,
                "reward": reward,
                "next_obs": next_obs,
                "done": done,
            }
            
            metrics = agent.update(experience)
            total_reward += reward
            obs = next_obs
        
        print(f"DQN Episode {episode + 1}: Total reward = {total_reward:.2f}")
    
    # Test that we can get metrics
    metrics = agent.get_metrics()
    assert isinstance(metrics, dict)
    
    # Test save/load functionality
    save_path = "/tmp/test_dqn_agent.pth"
    agent.save(save_path)
    
    # Create new agent and load
    new_agent = DQNAgent(dqn_config)
    new_agent.load(save_path)
    
    # Test that loaded agent can act
    obs, info = trading_env.reset()
    action = new_agent.act(obs)
    assert action.shape == (1,)
    assert 0 <= action[0] < dqn_config["action_dim"]


def test_ppo_smoke_test(trading_env, ppo_config):
    """Test that PPO agent can run for a few episodes without crashing."""
    agent = PPOAgent(ppo_config)
    
    # Run a few episodes
    for episode in range(3):
        obs, info = trading_env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, info = trading_env.step(action)
            done = terminated or truncated
            
            experience = {
                "obs": obs,
                "action": action,
                "reward": reward,
                "next_obs": next_obs,
                "done": done,
            }
            
            metrics = agent.update(experience)
            total_reward += reward
            obs = next_obs
        
        print(f"PPO Episode {episode + 1}: Total reward = {total_reward:.2f}")
    
    # Test that we can get metrics
    metrics = agent.get_metrics()
    assert isinstance(metrics, dict)
    
    # Test save/load functionality
    save_path = "/tmp/test_ppo_agent.pth"
    agent.save(save_path)
    
    # Create new agent and load
    new_agent = PPOAgent(ppo_config)
    new_agent.load(save_path)
    
    # Test that loaded agent can act
    obs, info = trading_env.reset()
    action = new_agent.act(obs)
    assert action.shape == (1,)
    assert 0 <= action[0] < ppo_config["action_dim"]


def test_actor_critic_smoke_test(trading_env, actor_critic_config):
    """Test that Actor-Critic agent can run for a few episodes without crashing."""
    agent = ActorCriticAgent(actor_critic_config)
    
    # Run a few episodes
    for episode in range(3):
        obs, info = trading_env.reset()
        done = False
        total_reward = 0
        
        while not done:
            action = agent.act(obs)
            next_obs, reward, terminated, truncated, info = trading_env.step(action)
            done = terminated or truncated
            
            experience = {
                "obs": obs,
                "action": action,
                "reward": reward,
                "next_obs": next_obs,
                "done": done,
            }
            
            metrics = agent.update(experience)
            total_reward += reward
            obs = next_obs
        
        print(f"Actor-Critic Episode {episode + 1}: Total reward = {total_reward:.2f}")
    
    # Test that we can get metrics
    metrics = agent.get_metrics()
    assert isinstance(metrics, dict)
    
    # Test save/load functionality
    save_path = "/tmp/test_actor_critic_agent.pth"
    agent.save(save_path)
    
    # Create new agent and load
    new_agent = ActorCriticAgent(actor_critic_config)
    new_agent.load(save_path)
    
    # Test that loaded agent can act
    obs, info = trading_env.reset()
    action = new_agent.act(obs)
    assert action.shape == (1,)
    assert 0 <= action[0] < actor_critic_config["action_dim"]


def test_agents_with_continuous_actions():
    """Test agents with continuous action spaces."""
    # Create environment with continuous actions
    dates = pd.date_range(start="2023-01-01", periods=50, freq="D")
    np.random.seed(42)
    
    returns = np.random.randn(50) * 0.02
    prices = 100 * np.exp(np.cumsum(returns))
    
    data = pd.DataFrame({
        "Open": prices * (1 + np.random.randn(50) * 0.005),
        "High": prices * (1 + np.abs(np.random.randn(50)) * 0.01),
        "Low": prices * (1 - np.abs(np.random.randn(50)) * 0.01),
        "Close": prices,
        "Volume": np.random.randint(1000000, 5000000, 50),
    }, index=dates)
    
    data["SMA_20"] = data["Close"].rolling(window=20).mean()
    data["RSI"] = 50 + np.random.randn(50) * 10
    data["returns"] = data["Close"].pct_change()
    data = data.fillna(0)
    
    # Environment config with continuous actions
    config = {
        "initial_balance": 10000.0,
        "transaction_cost": 0.001,
        "slippage": 0.0005,
        "max_position_size": 1.0,
        "max_leverage": 1.0,
        "allow_short": False,
        "action_space": {"type": "continuous"},
        "reward": {"type": "pnl", "normalize": True},
        "episode": {"max_steps": 25, "random_start": False},
        "observation": {"include_portfolio_state": True, "normalize_prices": True},
        "risk_management": {"max_drawdown_limit": 0.5},
    }
    
    env = TradingEnvironment(data, config)
    obs_dim = env.observation_space.shape[0]
    
    # Test PPO with continuous actions
    ppo_config = {
        "obs_dim": obs_dim,
        "action_dim": 1,  # Single continuous action
        "discrete": False,
        "hidden_dims": [32, 32],
        "lr": 0.0003,
        "gamma": 0.99,
        "batch_size": 64,
        "minibatch_size": 16,
        "ppo_epochs": 2,
    }
    
    agent = PPOAgent(ppo_config)
    
    # Run one episode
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
        
        agent.update(experience)
        obs = next_obs
    
    # Test Actor-Critic with continuous actions
    ac_config = {
        "obs_dim": obs_dim,
        "action_dim": 1,  # Single continuous action
        "discrete": False,
        "hidden_dims": [32, 32],
        "lr": 0.0003,
        "gamma": 0.99,
        "batch_size": 64,
    }
    
    agent = ActorCriticAgent(ac_config)
    
    # Run one episode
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
        
        agent.update(experience)
        obs = next_obs


if __name__ == "__main__":
    # Run smoke tests manually
    pytest.main([__file__, "-v"])