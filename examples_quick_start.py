#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from trading_env import DataIngestion, TradingEnvironment
from trading_env.utils import load_config


def main():
    print("=" * 60)
    print("Trading Environment Quick Start")
    print("=" * 60)
    
    print("\n1. Loading configurations...")
    data_config = load_config("configs/data_config.yaml")
    env_config = load_config("configs/env_config.yaml")
    print("   ✓ Configurations loaded")
    
    print("\n2. Initializing data ingestion...")
    data_loader = DataIngestion(data_config)
    print("   ✓ Data loader initialized")
    
    print("\n3. Downloading data for AAPL...")
    train_data = data_loader.get_data("AAPL", split="train")
    print(f"   ✓ Downloaded {len(train_data)} trading days")
    print(f"   ✓ Features: {train_data.columns.tolist()}")
    
    print("\n4. Creating trading environment...")
    env = TradingEnvironment(train_data, env_config)
    print(f"   ✓ Environment created")
    print(f"   ✓ Initial balance: ${env.initial_balance:,.2f}")
    print(f"   ✓ Action space: {env.action_space}")
    print(f"   ✓ Observation space shape: {env.observation_space.shape}")
    
    print("\n5. Running a sample episode with random actions...")
    obs, info = env.reset(seed=42)
    
    total_reward = 0
    step_count = 0
    done = False
    
    while not done and step_count < 50:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated
        step_count += 1
    
    print(f"   ✓ Episode completed after {step_count} steps")
    print(f"   ✓ Total reward: {total_reward:.4f}")
    
    print("\n6. Final Results:")
    print(f"   • Final Portfolio Value: ${info['total_value']:,.2f}")
    print(f"   • Return: {(info['total_value'] / env.initial_balance - 1) * 100:.2f}%")
    print(f"   • Max Drawdown: {info['max_drawdown'] * 100:.2f}%")
    print(f"   • Number of Trades: {info['num_trades']}")
    
    print("\n" + "=" * 60)
    print("Quick start completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("  - Check out the Jupyter notebook in notebooks/demo.ipynb")
    print("  - Run tests with: pytest tests/")
    print("  - Customize configs in configs/ directory")
    print("  - Train your own RL agent!")


if __name__ == "__main__":
    main()
