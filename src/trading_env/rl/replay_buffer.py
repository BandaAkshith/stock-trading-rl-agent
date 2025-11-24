import random
from collections import deque
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


class ReplayBuffer:
    """Simple replay buffer for experience replay."""
    
    def __init__(self, capacity: int, seed: Optional[int] = None):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        if seed is not None:
            random.seed(seed)
    
    def add(self, experience: Dict[str, Any]) -> None:
        """Add experience to buffer."""
        self.buffer.append(experience)
    
    def sample(self, batch_size: int) -> List[Dict[str, Any]]:
        """Sample random batch of experiences."""
        return random.sample(self.buffer, batch_size)
    
    def __len__(self) -> int:
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """Prioritized replay buffer using importance sampling."""
    
    def __init__(
        self, 
        capacity: int, 
        alpha: float = 0.6, 
        beta: float = 0.4, 
        beta_increment: float = 0.001,
        epsilon: float = 1e-6,
        seed: Optional[int] = None
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon
        
        self.buffer = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        
        if seed is not None:
            np.random.seed(seed)
    
    def add(self, experience: Dict[str, Any], priority: Optional[float] = None) -> None:
        """Add experience with priority."""
        if priority is None:
            priority = max(self.priorities.max() if self.size > 0 else 1.0, self.epsilon)
        
        if self.size < self.capacity:
            self.buffer.append(experience)
            self.size += 1
        else:
            self.buffer[self.position] = experience
        
        self.priorities[self.position] = priority
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int) -> Tuple[List[Dict[str, Any]], np.ndarray, np.ndarray]:
        """Sample batch with importance sampling weights."""
        if self.size == 0:
            return [], np.array([]), np.array([])
        
        priorities = self.priorities[:self.size]
        probs = priorities ** self.alpha
        probs /= probs.sum()
        
        indices = np.random.choice(self.size, batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        
        # Importance sampling weights
        weights = (self.size * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        
        # Anneal beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        return samples, indices, weights
    
    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        """Update priorities of sampled experiences."""
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + self.epsilon
    
    def __len__(self) -> int:
        return self.size