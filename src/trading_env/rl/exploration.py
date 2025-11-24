import random
from typing import Optional
import numpy as np


class EpsilonGreedy:
    """Epsilon-greedy exploration strategy."""
    
    def __init__(
        self, 
        initial_epsilon: float = 1.0, 
        final_epsilon: float = 0.01, 
        decay_steps: int = 10000,
        seed: Optional[int] = None
    ):
        self.initial_epsilon = initial_epsilon
        self.final_epsilon = final_epsilon
        self.decay_steps = decay_steps
        self.current_step = 0
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
    
    def select_action(self, q_values: np.ndarray, deterministic: bool = False) -> int:
        """Select action using epsilon-greedy policy."""
        if deterministic or random.random() > self.get_epsilon():
            return int(np.argmax(q_values))
        else:
            return random.randint(0, len(q_values) - 1)
    
    def get_epsilon(self) -> float:
        """Get current epsilon value."""
        if self.current_step >= self.decay_steps:
            return self.final_epsilon
        
        decay = (self.decay_steps - self.current_step) / self.decay_steps
        return self.final_epsilon + (self.initial_epsilon - self.final_epsilon) * decay
    
    def step(self) -> None:
        """Increment step counter for epsilon decay."""
        self.current_step += 1


class OrnsteinUhlenbeckNoise:
    """Ornstein-Uhlenbeck noise for continuous action spaces."""
    
    def __init__(
        self, 
        action_dim: int, 
        mu: float = 0.0, 
        theta: float = 0.15, 
        sigma: float = 0.2, 
        dt: float = 1e-2,
        seed: Optional[int] = None
    ):
        self.action_dim = action_dim
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.dt = dt
        
        if seed is not None:
            np.random.seed(seed)
        
        self.state = np.ones(action_dim) * mu
        self.reset()
    
    def sample(self) -> np.ndarray:
        """Sample noise from Ornstein-Uhlenbeck process."""
        dx = self.theta * (self.mu - self.state) * self.dt
        dx += self.sigma * np.sqrt(self.dt) * np.random.randn(self.action_dim)
        self.state += dx
        return self.state.copy()
    
    def reset(self) -> None:
        """Reset noise state."""
        self.state = np.ones(self.action_dim) * self.mu