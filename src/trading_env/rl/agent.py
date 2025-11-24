from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple
import numpy as np


class Agent(ABC):
    """Abstract base class for RL agents."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.training = True
        
    @abstractmethod
    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Select an action given an observation."""
        pass
    
    @abstractmethod
    def update(self, experience: Dict[str, Any]) -> Dict[str, float]:
        """Update the agent with experience and return metrics."""
        pass
    
    @abstractmethod
    def save(self, path: str) -> None:
        """Save agent state to disk."""
        pass
    
    @abstractmethod
    def load(self, path: str) -> None:
        """Load agent state from disk."""
        pass
    
    def set_training_mode(self, training: bool) -> None:
        """Set training mode (affects exploration, etc.)."""
        self.training = training
        
    def get_metrics(self) -> Dict[str, float]:
        """Get current training metrics."""
        return {}