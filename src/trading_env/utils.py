import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple


def calculate_sharpe_ratio(
    returns: np.ndarray, risk_free_rate: float = 0.02, periods_per_year: int = 252
) -> float:
    if len(returns) == 0:
        return 0.0
    
    excess_returns = returns - (risk_free_rate / periods_per_year)
    if np.std(returns) == 0:
        return 0.0
    
    sharpe = np.sqrt(periods_per_year) * np.mean(excess_returns) / np.std(returns)
    return float(sharpe)


def calculate_max_drawdown(portfolio_values: np.ndarray) -> float:
    if len(portfolio_values) == 0:
        return 0.0
    
    cumulative_max = np.maximum.accumulate(portfolio_values)
    drawdowns = (portfolio_values - cumulative_max) / cumulative_max
    max_drawdown = np.min(drawdowns)
    return float(max_drawdown)


def calculate_sortino_ratio(
    returns: np.ndarray, risk_free_rate: float = 0.02, periods_per_year: int = 252
) -> float:
    if len(returns) == 0:
        return 0.0
    
    excess_returns = returns - (risk_free_rate / periods_per_year)
    downside_returns = returns[returns < 0]
    
    if len(downside_returns) == 0 or np.std(downside_returns) == 0:
        return 0.0
    
    sortino = np.sqrt(periods_per_year) * np.mean(excess_returns) / np.std(downside_returns)
    return float(sortino)


def normalize_data(data: pd.DataFrame, method: str = "minmax") -> pd.DataFrame:
    if method == "minmax":
        return (data - data.min()) / (data.max() - data.min() + 1e-8)
    elif method == "zscore":
        return (data - data.mean()) / (data.std() + 1e-8)
    else:
        raise ValueError(f"Unknown normalization method: {method}")


def calculate_returns(prices: pd.Series) -> pd.Series:
    return prices.pct_change().fillna(0.0)


def calculate_log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices / prices.shift(1)).fillna(0.0)


def load_config(config_path: str) -> Dict[str, Any]:
    import yaml
    
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def split_data_by_date(
    data: pd.DataFrame, train_ratio: float = 0.7, val_ratio: float = 0.15
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    train_data = data.iloc[:train_end]
    val_data = data.iloc[train_end:val_end]
    test_data = data.iloc[val_end:]
    
    return train_data, val_data, test_data


def format_currency(value: float) -> str:
    return f"${value:,.2f}"


def calculate_position_value(position: float, current_price: float) -> float:
    return position * current_price


def calculate_total_portfolio_value(cash: float, position: float, current_price: float) -> float:
    return cash + calculate_position_value(position, current_price)
