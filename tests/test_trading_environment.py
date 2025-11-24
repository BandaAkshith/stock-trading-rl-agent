import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from trading_env.trading_environment import TradingEnvironment
from trading_env.data_ingestion import DataIngestion


@pytest.fixture
def sample_data():
    dates = pd.date_range(start="2023-01-01", periods=100, freq="D")
    np.random.seed(42)
    
    data = pd.DataFrame({
        "Open": 100 + np.cumsum(np.random.randn(100) * 2),
        "High": 102 + np.cumsum(np.random.randn(100) * 2),
        "Low": 98 + np.cumsum(np.random.randn(100) * 2),
        "Close": 100 + np.cumsum(np.random.randn(100) * 2),
        "Volume": np.random.randint(1000000, 5000000, 100),
    }, index=dates)
    
    data["SMA_20"] = data["Close"].rolling(window=20).mean()
    data["RSI"] = 50 + np.random.randn(100) * 10
    data["returns"] = data["Close"].pct_change()
    
    data = data.fillna(0)
    
    return data


@pytest.fixture
def env_config():
    return {
        "initial_balance": 10000.0,
        "transaction_cost": 0.001,
        "slippage": 0.0005,
        "max_position_size": 1.0,
        "max_leverage": 1.0,
        "allow_short": False,
        "action_space": {
            "type": "discrete",
            "discrete_actions": 3,
        },
        "reward": {
            "type": "risk_adjusted_pnl",
            "risk_free_rate": 0.02,
            "lookback_window": 20,
            "normalize": True,
        },
        "episode": {
            "max_steps": 50,
            "random_start": False,
        },
        "observation": {
            "include_portfolio_state": True,
        },
        "risk_management": {
            "max_drawdown_limit": 0.5,
            "min_balance": 0.0,
        },
        "features": {
            "lookback_window": 10,
        },
        "logging": {
            "log_trades": True,
            "verbose": False,
        }
    }


@pytest.fixture
def trading_env(sample_data, env_config):
    return TradingEnvironment(sample_data, env_config)


def test_environment_initialization(trading_env):
    assert trading_env.initial_balance == 10000.0
    assert trading_env.transaction_cost == 0.001
    assert trading_env.action_type == "discrete"
    assert trading_env.action_space.n == 3


def test_reset(trading_env):
    obs, info = trading_env.reset()
    
    assert isinstance(obs, np.ndarray)
    assert isinstance(info, dict)
    assert trading_env.balance == 10000.0
    assert trading_env.position == 0.0
    assert "total_value" in info
    assert "balance" in info


def test_observation_shape(trading_env):
    obs, _ = trading_env.reset()
    
    expected_shape = trading_env.observation_space.shape
    assert obs.shape == expected_shape


def test_step_hold_action(trading_env):
    trading_env.reset()
    initial_balance = trading_env.balance
    
    obs, reward, terminated, truncated, info = trading_env.step(0)
    
    assert isinstance(obs, np.ndarray)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert isinstance(info, dict)
    
    assert trading_env.balance == initial_balance
    assert trading_env.position == 0.0


def test_step_buy_action(trading_env):
    trading_env.reset()
    initial_balance = trading_env.balance
    
    obs, reward, terminated, truncated, info = trading_env.step(1)
    
    assert trading_env.balance < initial_balance
    assert trading_env.position > 0.0
    assert len(trading_env.trades_history) == 1


def test_step_sell_action(trading_env):
    trading_env.reset()
    
    trading_env.step(1)
    balance_after_buy = trading_env.balance
    position_after_buy = trading_env.position
    
    obs, reward, terminated, truncated, info = trading_env.step(2)
    
    assert trading_env.balance > balance_after_buy
    assert trading_env.position < position_after_buy


def test_multiple_steps(trading_env):
    obs, info = trading_env.reset()
    
    for i in range(10):
        action = np.random.choice([0, 1, 2])
        obs, reward, terminated, truncated, info = trading_env.step(action)
        
        if terminated or truncated:
            break
    
    assert trading_env.current_step > trading_env.start_step


def test_episode_termination(trading_env, sample_data, env_config):
    env_config["episode"]["max_steps"] = 5
    env = TradingEnvironment(sample_data, env_config)
    
    env.reset()
    
    for i in range(10):
        obs, reward, terminated, truncated, info = env.step(0)
        
        if terminated or truncated:
            break
    
    assert terminated or truncated


def test_continuous_action_space(sample_data, env_config):
    env_config["action_space"]["type"] = "continuous"
    env = TradingEnvironment(sample_data, env_config)
    
    obs, info = env.reset()
    
    action = np.array([0.5])
    obs, reward, terminated, truncated, info = env.step(action)
    
    assert env.position > 0.0


def test_portfolio_tracking(trading_env):
    trading_env.reset()
    
    trading_env.step(1)
    trading_env.step(0)
    trading_env.step(2)
    
    assert len(trading_env.portfolio_history) == 4
    assert len(trading_env.returns_history) >= 1


def test_transaction_costs(trading_env):
    trading_env.reset()
    initial_balance = trading_env.balance
    current_price = trading_env._get_current_price()
    
    trading_env.step(1)
    
    expected_max_balance = initial_balance - current_price * (1 + trading_env.slippage)
    assert trading_env.balance < expected_max_balance


def test_max_drawdown_limit(sample_data, env_config):
    env_config["risk_management"]["max_drawdown_limit"] = 0.01
    
    declining_data = sample_data.copy()
    declining_data["Close"] = np.linspace(100, 50, len(declining_data))
    
    env = TradingEnvironment(declining_data, env_config)
    env.reset()
    
    env.step(1)
    
    for i in range(50):
        obs, reward, terminated, truncated, info = env.step(0)
        if terminated:
            break
    
    max_dd = info.get("max_drawdown", 0)
    assert abs(max_dd) >= env_config["risk_management"]["max_drawdown_limit"] or terminated


def test_reset_reproducibility(trading_env):
    obs1, _ = trading_env.reset(seed=42)
    obs2, _ = trading_env.reset(seed=42)
    
    np.testing.assert_array_equal(obs1, obs2)


def test_info_dict_contents(trading_env):
    obs, info = trading_env.reset()
    
    required_keys = ["balance", "position", "total_value", "current_price", "max_drawdown"]
    for key in required_keys:
        assert key in info


def test_no_short_selling_when_disabled(trading_env):
    trading_env.reset()
    
    obs, reward, terminated, truncated, info = trading_env.step(2)
    
    assert trading_env.position == 0.0


def test_position_limit(sample_data, env_config):
    env_config["max_position_size"] = 0.5
    env = TradingEnvironment(sample_data, env_config)
    
    env.reset()
    
    for i in range(5):
        env.step(1)
    
    current_price = env._get_current_price()
    max_position = (env_config["max_position_size"] * env.initial_balance) / current_price
    
    assert env.position <= max_position * 1.1
