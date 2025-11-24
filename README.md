# Trading Environment

A Gymnasium-compliant reinforcement learning environment for simulating realistic trading scenarios with transaction costs, slippage, and risk-adjusted rewards.

## Features

- **Data Ingestion Layer**: Download and cache historical OHLCV data from multiple sources (yfinance)
- **Technical Indicators**: Automatic computation of SMA, EMA, RSI, MACD, Bollinger Bands, ATR
- **Realistic Trading Simulation**: 
  - Transaction costs and slippage
  - Position limits and leverage constraints
  - Cash and equity bookkeeping
  - Short selling support (configurable)
- **Flexible Action Spaces**: Both discrete (hold/buy/sell) and continuous action spaces
- **Risk-Adjusted Rewards**: PnL, Sharpe ratio, and custom risk-adjusted metrics
- **Train/Val/Test Splits**: Proper data splitting for ML workflows
- **Comprehensive Testing**: Unit tests for all major components

## Project Structure

```
.
├── src/
│   └── trading_env/
│       ├── __init__.py
│       ├── data_ingestion.py      # Data download and preprocessing
│       ├── trading_environment.py  # Gymnasium trading environment
│       └── utils.py                # Helper functions
├── configs/
│   ├── data_config.yaml           # Data ingestion configuration
│   └── env_config.yaml            # Environment configuration
├── notebooks/
│   └── demo.ipynb                 # Demonstration notebook
├── tests/
│   ├── test_data_ingestion.py    # Data ingestion tests
│   └── test_trading_environment.py # Environment tests
├── pyproject.toml                 # Project metadata and dependencies
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Installation

### Using pip

```bash
pip install -r requirements.txt
```

### Using pip in editable mode (for development)

```bash
pip install -e .
```

### Development dependencies

```bash
pip install -e ".[dev]"
```

## Quick Start

### 1. Configure Data Ingestion

Edit `configs/data_config.yaml` to specify tickers, date ranges, and technical indicators:

```yaml
tickers:
  - AAPL
  - MSFT
  - GOOGL

start_date: "2020-01-01"
end_date: "2024-01-01"

splits:
  train: 0.7
  val: 0.15
  test: 0.15
```

### 2. Download and Prepare Data

```python
from trading_env import DataIngestion
from trading_env.utils import load_config

# Load configuration
data_config = load_config("configs/data_config.yaml")

# Initialize data ingestion
data_loader = DataIngestion(data_config)

# Get training data for a specific ticker
train_data = data_loader.get_data("AAPL", split="train")
```

### 3. Create Trading Environment

```python
from trading_env import TradingEnvironment
from trading_env.utils import load_config

# Load environment configuration
env_config = load_config("configs/env_config.yaml")

# Create environment
env = TradingEnvironment(train_data, env_config)

# Reset environment
observation, info = env.reset()

# Take actions
for _ in range(100):
    action = env.action_space.sample()  # Random action
    observation, reward, terminated, truncated, info = env.step(action)
    
    if terminated or truncated:
        observation, info = env.reset()
```

### 4. Use with Reinforcement Learning

```python
import torch
import torch.nn as nn
from trading_env import TradingEnvironment, DataIngestion
from trading_env.utils import load_config

# Load configurations
data_config = load_config("configs/data_config.yaml")
env_config = load_config("configs/env_config.yaml")

# Prepare data
data_loader = DataIngestion(data_config)
train_data = data_loader.get_data("AAPL", split="train")

# Create environment
env = TradingEnvironment(train_data, env_config)

# Your RL training loop here
# The environment follows standard Gymnasium API
```

## Configuration

### Data Configuration (`configs/data_config.yaml`)

- **tickers**: List of stock tickers to download
- **start_date** / **end_date**: Date range for historical data
- **splits**: Train/validation/test split ratios
- **cache_dir**: Directory to cache downloaded data
- **technical_indicators**: List of indicators to compute (SMA, RSI, MACD, etc.)
- **features**: Additional feature engineering options

### Environment Configuration (`configs/env_config.yaml`)

- **initial_balance**: Starting capital for trading
- **transaction_cost**: Commission rate per trade (e.g., 0.001 = 0.1%)
- **slippage**: Slippage rate (e.g., 0.0005 = 0.05%)
- **max_position_size**: Maximum fraction of portfolio in a single position
- **allow_short**: Whether to allow short selling
- **action_space**: 
  - `type`: "discrete" or "continuous"
  - `discrete_actions`: Number of discrete actions (default: 3 for hold/buy/sell)
- **reward**:
  - `type`: "pnl", "risk_adjusted_pnl", or "sharpe"
  - `risk_free_rate`: Annual risk-free rate for Sharpe calculation
  - `lookback_window`: Window for computing risk metrics
- **episode**:
  - `max_steps`: Maximum steps per episode
  - `random_start`: Whether to start at random positions in data
- **risk_management**:
  - `max_drawdown_limit`: Episode terminates if exceeded
  - `min_balance`: Episode terminates if balance falls below this

## Action Space

### Discrete Actions (default)

- **0**: Hold (do nothing)
- **1**: Buy (purchase with available cash)
- **2**: Sell (sell current position)

### Continuous Actions

- **[-1, 1]**: Continuous action where:
  - -1 = Sell all holdings
  - 0 = Hold
  - +1 = Buy with all available cash

## Observation Space

The observation includes:

1. **Market Features** (lookback window):
   - OHLCV data
   - Technical indicators (SMA, RSI, MACD, etc.)
   - Price returns and other engineered features

2. **Portfolio State** (if enabled):
   - Normalized cash balance
   - Normalized position value
   - Normalized total portfolio value
   - Position size
   - Current timestep

## Reward Functions

### 1. Simple PnL
Returns the percentage change in portfolio value at each step.

### 2. Risk-Adjusted PnL (Sharpe Ratio)
Computes a rolling Sharpe ratio over recent returns, rewarding consistent gains while penalizing volatility.

### 3. Custom Rewards
Extend the `_compute_reward` method to implement custom reward functions.

## Running Tests

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_trading_environment.py

# Run with coverage
pytest --cov=src tests/

# Run with verbose output
pytest -v tests/
```

## Example Use Cases

### 1. Train a DQN Agent

```python
import torch
import torch.nn as nn
from trading_env import TradingEnvironment, DataIngestion
from trading_env.utils import load_config

# Setup
data_config = load_config("configs/data_config.yaml")
env_config = load_config("configs/env_config.yaml")
data_loader = DataIngestion(data_config)

# Get data
train_data = data_loader.get_data("AAPL", split="train")
env = TradingEnvironment(train_data, env_config)

# Define your DQN model
class DQN(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_size)
        )
    
    def forward(self, x):
        return self.network(x)

# Initialize model
obs_size = env.observation_space.shape[0]
action_size = env.action_space.n
model = DQN(obs_size, action_size)

# Training loop (simplified)
optimizer = torch.optim.Adam(model.parameters())
```

### 2. Backtesting Strategy

```python
from trading_env import TradingEnvironment, DataIngestion
from trading_env.utils import load_config

data_config = load_config("configs/data_config.yaml")
env_config = load_config("configs/env_config.yaml")

data_loader = DataIngestion(data_config)
test_data = data_loader.get_data("AAPL", split="test")

env = TradingEnvironment(test_data, env_config)

# Simple momentum strategy
obs, info = env.reset()
done = False

while not done:
    # Get recent returns
    current_step = env.current_step
    if current_step > 5:
        recent_data = env.data.iloc[current_step-5:current_step]
        momentum = (recent_data["Close"].iloc[-1] / recent_data["Close"].iloc[0]) - 1
        
        # Simple rule: buy if momentum positive, sell if negative
        if momentum > 0.02:
            action = 1  # Buy
        elif momentum < -0.02:
            action = 2  # Sell
        else:
            action = 0  # Hold
    else:
        action = 0
    
    obs, reward, terminated, truncated, info = env.step(action)
    done = terminated or truncated

print(f"Final Portfolio Value: ${info['total_value']:.2f}")
print(f"Return: {(info['total_value'] / env.initial_balance - 1) * 100:.2f}%")
```

### 3. Multi-Asset Portfolio

```python
from trading_env import DataIngestion
from trading_env.utils import load_config

data_config = load_config("configs/data_config.yaml")
data_loader = DataIngestion(data_config)

# Get data for multiple tickers
all_data = data_loader.get_all_data(split="train")

# Create separate environments for each asset
# Or implement a multi-asset environment (future feature)
```

## Performance Metrics

The environment tracks various performance metrics:

- **Total Portfolio Value**: Cash + Position Value
- **Returns**: Percentage change in portfolio value
- **Sharpe Ratio**: Risk-adjusted return metric
- **Maximum Drawdown**: Largest peak-to-trough decline
- **Number of Trades**: Total trades executed
- **Transaction Costs**: Total costs from trading

Access these via the `info` dictionary returned by `step()` and `reset()`.

## Development

### Running in Development Mode

```bash
# Install in editable mode with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Format code
black src/ tests/

# Lint code
flake8 src/ tests/

# Type checking
mypy src/
```

### Adding New Features

1. **New Technical Indicators**: Add to `data_ingestion.py` in the `add_technical_indicators` method
2. **New Reward Functions**: Add to `trading_environment.py` in the `_compute_reward` method
3. **New Action Spaces**: Modify `trading_environment.py` action space initialization

## Troubleshooting

### Data Download Issues

If you encounter issues downloading data:

```python
# Force re-download
data = data_loader.get_data("AAPL", split="train", force_download=True)

# Clear cache
data_loader.clear_cache()
```

### Environment Reset Issues

Make sure to call `reset()` before the first `step()`:

```python
env = TradingEnvironment(data, config)
obs, info = env.reset()  # Required!
obs, reward, terminated, truncated, info = env.step(action)
```

## Citation

If you use this environment in your research, please cite:

```bibtex
@software{trading_env_2024,
  title = {Trading Environment: A Gymnasium-Compliant Trading Simulation},
  author = {Trading Env Team},
  year = {2024},
  url = {https://github.com/yourusername/trading-env}
}
```

## License

MIT License - see LICENSE file for details.

## Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Ensure all tests pass
5. Submit a pull request

## Roadmap

- [ ] Multi-asset portfolio support
- [ ] More data sources (Alpaca, Polygon, etc.)
- [ ] Additional technical indicators
- [ ] Advanced order types (limit, stop-loss, etc.)
- [ ] Live trading integration
- [ ] Visualization tools
- [ ] Pre-trained baseline models
- [ ] More sophisticated reward shaping

## Support

For issues, questions, or contributions, please open an issue on the GitHub repository.
