import numpy as np
from typing import Optional, Tuple


class ObservationNormalizer:
    """Normalizes observations using running statistics."""
    
    def __init__(self, shape: Tuple[int, ...], epsilon: float = 1e-8):
        self.shape = shape
        self.epsilon = epsilon
        self.mean = np.zeros(shape, dtype=np.float32)
        self.var = np.ones(shape, dtype=np.float32)
        self.count = 0
    
    def update(self, observation: np.ndarray) -> None:
        """Update running statistics with new observation."""
        observation = observation.astype(np.float32)
        self.count += 1
        
        if self.count == 1:
            self.mean = observation
            self.var = np.zeros_like(observation)
        else:
            delta = observation - self.mean
            new_mean = self.mean + delta / self.count
            new_var = self.var + delta * (observation - new_mean)
            
            self.mean = new_mean
            self.var = new_var / self.count
    
    def normalize(self, observation: np.ndarray) -> np.ndarray:
        """Normalize observation using current statistics."""
        std = np.sqrt(self.var + self.epsilon)
        return (observation - self.mean) / std
    
    def denormalize(self, normalized_obs: np.ndarray) -> np.ndarray:
        """Convert normalized observation back to original scale."""
        std = np.sqrt(self.var + self.epsilon)
        return normalized_obs * std + self.mean


class RewardNormalizer:
    """Normalizes rewards using running statistics."""
    
    def __init__(self, gamma: float = 0.99, epsilon: float = 1e-8):
        self.gamma = gamma
        self.epsilon = epsilon
        self.mean = 0.0
        self.var = 1.0
        self.count = 0
        self.running_return = 0.0
    
    def update(self, reward: float) -> None:
        """Update running statistics with new reward."""
        self.count += 1
        
        # Update running return for temporal difference
        self.running_return = self.running_return * self.gamma + reward
        
        if self.count == 1:
            self.mean = self.running_return
            self.var = 0.0
        else:
            delta = self.running_return - self.mean
            new_mean = self.mean + delta / self.count
            new_var = self.var + delta * (self.running_return - new_mean)
            
            self.mean = new_mean
            self.var = new_var / self.count
    
    def normalize(self, reward: float) -> float:
        """Normalize reward using current statistics."""
        std = np.sqrt(self.var + self.epsilon)
        return (reward - self.mean) / std