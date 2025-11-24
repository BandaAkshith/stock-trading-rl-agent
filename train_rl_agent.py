#!/usr/bin/env python3
"""
Simple training script for RL agents.

Usage:
    python train_rl_agent.py --agent dqn --config configs/dqn_config.yaml --episodes 100
    python train_rl_agent.py --agent ppo --config configs/ppo_config.yaml --episodes 100
    python train_rl_agent.py --agent actor_critic --config configs/actor_critic_config.yaml --episodes 100
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
import numpy as np
import yfinance as yaml

sys.path.insert(0, str(Path(__file__).parent / "src"))

from trading_env.data_ingestion import DataIngestion
from trading_env.trading_environment import TradingEnvironment
from trading_env.rl import DQNAgent, PPOAgent, ActorCriticAgent


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    import yaml
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_sample_data(ticker: str = "AAPL", period: str = "2y") -> pd.DataFrame:
    """Create sample data for training."""
    import yfinance as yf
    
    print(f"Downloading {ticker} data...")
    data = yf.download(ticker, period=period)
    
    # Add basic technical indicators
    data['SMA_20'] = data['Close'].rolling(window=20).mean()
    data['SMA_50'] = data['Close'].rolling(window=50).mean()
    data['RSI'] = 100 - (100 / (1 + data['Close'].diff().rolling(window=14).apply(
        lambda x: x[x > 0].mean() / -x[x < 0].mean() if len(x[x < 0]) > 0 else 1
    )))
    data['returns'] = data['Close'].pct_change()
    data['volatility'] = data['returns'].rolling(window=20).std()
    
    # Fill NaN values
    data = data.fillna(method='bfill').fillna(0)
    
    print(f"Loaded {len(data)} days of data")
    return data


def train_agent(agent_type: str, agent_config: dict, env_config: dict, num_episodes: int):
    """Train an RL agent."""
    # Create environment
    data = create_sample_data()
    env = TradingEnvironment(data, env_config)
    
    # Get environment dimensions
    obs_dim = env.observation_space.shape[0]
    if hasattr(env.action_space, 'n'):  # Discrete
        action_dim = env.action_space.n
        discrete = True
    else:  # Continuous
        action_dim = env.action_space.shape[0]
        discrete = False
    
    # Update agent config with environment info
    agent_config.update({
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "discrete": discrete,
    })
    
    # Create agent
    if agent_type == "dqn":
        agent = DQNAgent(agent_config)
    elif agent_type == "ppo":
        agent = PPOAgent(agent_config)
    elif agent_type == "actor_critic":
        agent = ActorCriticAgent(agent_config)
    else:
        raise ValueError(f"Unknown agent type: {agent_type}")
    
    print(f"Training {agent_type.upper()} agent for {num_episodes} episodes...")
    
    # Training loop
    episode_rewards = []
    episode_lengths = []
    
    for episode in range(num_episodes):
        obs, info = env.reset()
        done = False
        total_reward = 0
        step_count = 0
        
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
            
            total_reward += reward
            step_count += 1
            obs = next_obs
        
        episode_rewards.append(total_reward)
        episode_lengths.append(step_count)
        
        if (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(f"Episode {episode + 1}/{num_episodes} | "
                  f"Reward: {total_reward:.2f} | "
                  f"Avg (last 10): {avg_reward:.2f} | "
                  f"Steps: {step_count}")
    
    # Print summary
    print(f"\nTraining completed!")
    print(f"Average reward: {np.mean(episode_rewards):.2f} ± {np.std(episode_rewards):.2f}")
    print(f"Average episode length: {np.mean(episode_lengths):.1f}")
    
    # Save model
    model_path = f"models/{agent_type}_agent.pth"
    import os
    os.makedirs("models", exist_ok=True)
    agent.save(model_path)
    print(f"Model saved to {model_path}")
    
    return agent, episode_rewards, episode_lengths


def main():
    parser = argparse.ArgumentParser(description="Train RL agents for trading")
    parser.add_argument("--agent", type=str, required=True, 
                       choices=["dqn", "ppo", "actor_critic"],
                       help="Type of agent to train")
    parser.add_argument("--config", type=str, required=True,
                       help="Path to agent configuration file")
    parser.add_argument("--episodes", type=int, default=100,
                       help="Number of training episodes")
    parser.add_argument("--env-config", type=str, default="configs/env_config.yaml",
                       help="Path to environment configuration file")
    
    args = parser.parse_args()
    
    # Load configurations
    agent_config = load_config(args.config)
    env_config = load_config(args.env_config)
    
    # Train agent
    agent, rewards, lengths = train_agent(
        args.agent, 
        agent_config, 
        env_config, 
        args.episodes
    )
    
    print(f"\n{args.agent.upper()} agent training completed successfully!")


if __name__ == "__main__":
    main()