import gymnasium as gym
import numpy as np
import pandas as pd
from typing import Dict, Tuple, Optional, Any
from gymnasium import spaces

from trading_env.utils import (
    calculate_sharpe_ratio,
    calculate_max_drawdown,
    calculate_total_portfolio_value,
    calculate_position_value,
)


class TradingEnvironment(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 1}
    
    def __init__(
        self,
        data: pd.DataFrame,
        config: Dict[str, Any],
        render_mode: Optional[str] = None
    ):
        super().__init__()
        
        self.data = data.reset_index(drop=True)
        self.config = config
        self.render_mode = render_mode
        
        self.initial_balance = config.get("initial_balance", 100000.0)
        self.transaction_cost = config.get("transaction_cost", 0.001)
        self.slippage = config.get("slippage", 0.0005)
        self.max_position_size = config.get("max_position_size", 1.0)
        self.max_leverage = config.get("max_leverage", 1.0)
        self.allow_short = config.get("allow_short", False)
        
        action_config = config.get("action_space", {})
        self.action_type = action_config.get("type", "discrete")
        
        if self.action_type == "discrete":
            self.action_space = spaces.Discrete(action_config.get("discrete_actions", 3))
        else:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        
        reward_config = config.get("reward", {})
        self.reward_type = reward_config.get("type", "risk_adjusted_pnl")
        self.risk_free_rate = reward_config.get("risk_free_rate", 0.02)
        self.reward_lookback = reward_config.get("lookback_window", 20)
        self.normalize_rewards = reward_config.get("normalize", True)
        
        episode_config = config.get("episode", {})
        self.max_steps = episode_config.get("max_steps", 252)
        self.random_start = episode_config.get("random_start", True)
        
        risk_config = config.get("risk_management", {})
        self.max_drawdown_limit = risk_config.get("max_drawdown_limit", 0.5)
        self.min_balance = risk_config.get("min_balance", 0.0)
        
        logging_config = config.get("logging", {})
        self.log_trades = logging_config.get("log_trades", True)
        self.verbose = logging_config.get("verbose", False)
        
        self._compute_observation_space()
        
        self.reset()
    
    def _compute_observation_space(self):
        obs_config = self.config.get("observation", {})
        self.include_portfolio_state = obs_config.get("include_portfolio_state", True)
        
        lookback = self.config.get("features", {}).get("lookback_window", 20)
        
        price_features = ["Open", "High", "Low", "Close", "Volume"]
        available_features = [col for col in price_features if col in self.data.columns]
        
        tech_indicators = [
            col for col in self.data.columns 
            if col not in price_features and col not in ["Dividends", "Stock Splits"]
        ]
        available_features.extend(tech_indicators)
        
        self.feature_columns = available_features
        n_features = len(self.feature_columns)
        
        obs_size = n_features * lookback
        
        if self.include_portfolio_state:
            obs_size += 5
        
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_size,), dtype=np.float32
        )
        
        self.lookback = lookback
    
    def reset(
        self, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        
        if self.random_start:
            max_start = len(self.data) - self.max_steps - self.lookback - 1
            if max_start > 0:
                self.start_step = self.np_random.integers(0, max_start)
            else:
                self.start_step = 0
        else:
            self.start_step = 0
        
        self.current_step = self.start_step + self.lookback
        
        self.balance = self.initial_balance
        self.position = 0.0
        self.position_value = 0.0
        self.total_value = self.initial_balance
        
        self.portfolio_history = [self.initial_balance]
        self.returns_history = []
        self.trades_history = []
        
        self.done = False
        self.truncated = False
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def _get_observation(self) -> np.ndarray:
        start_idx = self.current_step - self.lookback
        end_idx = self.current_step
        
        if start_idx < 0:
            start_idx = 0
        
        data_window = self.data.iloc[start_idx:end_idx][self.feature_columns].values
        
        if len(data_window) < self.lookback:
            padding = np.zeros((self.lookback - len(data_window), len(self.feature_columns)))
            data_window = np.vstack([padding, data_window])
        
        data_window = data_window.flatten()
        
        if self.include_portfolio_state:
            current_price = self._get_current_price()
            self.position_value = calculate_position_value(self.position, current_price)
            self.total_value = self.balance + self.position_value
            
            portfolio_state = np.array([
                self.balance / self.initial_balance,
                self.position_value / self.initial_balance,
                self.total_value / self.initial_balance,
                self.position / (self.initial_balance / current_price + 1e-8),
                len(self.portfolio_history)
            ], dtype=np.float32)
            
            observation = np.concatenate([data_window, portfolio_state])
        else:
            observation = data_window
        
        return observation.astype(np.float32)
    
    def _get_current_price(self) -> float:
        return float(self.data.iloc[self.current_step]["Close"])
    
    def _get_info(self) -> Dict[str, Any]:
        current_price = self._get_current_price()
        self.position_value = calculate_position_value(self.position, current_price)
        self.total_value = self.balance + self.position_value
        
        max_dd = calculate_max_drawdown(np.array(self.portfolio_history))
        
        info = {
            "step": self.current_step,
            "balance": self.balance,
            "position": self.position,
            "position_value": self.position_value,
            "total_value": self.total_value,
            "current_price": current_price,
            "max_drawdown": max_dd,
            "num_trades": len(self.trades_history),
        }
        
        return info
    
    def _execute_trade(self, action_value: float) -> float:
        current_price = self._get_current_price()
        
        price_with_slippage = current_price * (1 + self.slippage * np.sign(action_value))
        
        if action_value > 0:
            max_shares_to_buy = self.balance / price_with_slippage
            shares_to_buy = min(
                max_shares_to_buy * action_value,
                (self.max_position_size * self.initial_balance / price_with_slippage) - self.position
            )
            
            if shares_to_buy > 0:
                cost = shares_to_buy * price_with_slippage
                transaction_fee = cost * self.transaction_cost
                total_cost = cost + transaction_fee
                
                if total_cost <= self.balance:
                    self.balance -= total_cost
                    self.position += shares_to_buy
                    
                    if self.log_trades:
                        self.trades_history.append({
                            "step": self.current_step,
                            "action": "BUY",
                            "shares": shares_to_buy,
                            "price": price_with_slippage,
                            "cost": total_cost,
                        })
                    
                    return total_cost
        
        elif action_value < 0:
            shares_to_sell = min(self.position, abs(action_value) * self.position)
            
            if not self.allow_short and shares_to_sell > self.position:
                shares_to_sell = self.position
            
            if shares_to_sell > 0:
                proceeds = shares_to_sell * price_with_slippage
                transaction_fee = proceeds * self.transaction_cost
                net_proceeds = proceeds - transaction_fee
                
                self.balance += net_proceeds
                self.position -= shares_to_sell
                
                if self.log_trades:
                    self.trades_history.append({
                        "step": self.current_step,
                        "action": "SELL",
                        "shares": shares_to_sell,
                        "price": price_with_slippage,
                        "proceeds": net_proceeds,
                    })
                
                return -net_proceeds
        
        return 0.0
    
    def _compute_reward(self) -> float:
        current_price = self._get_current_price()
        current_total_value = calculate_total_portfolio_value(
            self.balance, self.position, current_price
        )
        
        self.portfolio_history.append(current_total_value)
        
        if len(self.portfolio_history) > 1:
            prev_value = self.portfolio_history[-2]
            current_return = (current_total_value - prev_value) / prev_value
            self.returns_history.append(current_return)
        else:
            current_return = 0.0
        
        if self.reward_type == "pnl":
            reward = current_return
        
        elif self.reward_type == "risk_adjusted_pnl" or self.reward_type == "sharpe":
            if len(self.returns_history) >= self.reward_lookback:
                recent_returns = np.array(self.returns_history[-self.reward_lookback:])
                sharpe = calculate_sharpe_ratio(recent_returns, self.risk_free_rate)
                reward = sharpe
            else:
                reward = current_return
        
        else:
            reward = current_return
        
        if self.normalize_rewards and len(self.returns_history) > 1:
            returns_std = np.std(self.returns_history) + 1e-8
            reward = reward / returns_std
        
        return float(reward)
    
    def step(self, action: int | np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        if self.done or self.truncated:
            raise RuntimeError("Episode has ended. Call reset() to start a new episode.")
        
        if self.action_type == "discrete":
            if action == 0:
                action_value = 0.0
            elif action == 1:
                action_value = 1.0
            elif action == 2:
                action_value = -1.0
            else:
                action_value = 0.0
        else:
            action_value = float(np.clip(action, -1.0, 1.0))
        
        self._execute_trade(action_value)
        
        reward = self._compute_reward()
        
        self.current_step += 1
        
        max_dd = calculate_max_drawdown(np.array(self.portfolio_history))
        terminated = (
            self.current_step >= len(self.data) - 1 or
            self.total_value <= self.min_balance or
            abs(max_dd) >= self.max_drawdown_limit
        )
        
        truncated = self.current_step >= self.start_step + self.lookback + self.max_steps
        
        self.done = terminated
        self.truncated = truncated
        
        observation = self._get_observation()
        info = self._get_info()
        
        if self.verbose:
            print(f"Step {self.current_step}: Action={action_value:.2f}, "
                  f"Reward={reward:.4f}, Total Value={self.total_value:.2f}")
        
        return observation, reward, terminated, truncated, info
    
    def render(self):
        if self.render_mode == "human":
            current_price = self._get_current_price()
            print(f"\n--- Step {self.current_step} ---")
            print(f"Current Price: ${current_price:.2f}")
            print(f"Balance: ${self.balance:.2f}")
            print(f"Position: {self.position:.4f} shares")
            print(f"Position Value: ${self.position_value:.2f}")
            print(f"Total Portfolio Value: ${self.total_value:.2f}")
            print(f"Return: {(self.total_value / self.initial_balance - 1) * 100:.2f}%")
            
            if len(self.portfolio_history) > 1:
                max_dd = calculate_max_drawdown(np.array(self.portfolio_history))
                print(f"Max Drawdown: {max_dd * 100:.2f}%")
    
    def close(self):
        pass
