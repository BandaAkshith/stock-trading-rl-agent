import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from typing import Any, Dict, Optional, Tuple
import os

from .agent import Agent
from .replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
from .exploration import EpsilonGreedy


class DQNNetwork(nn.Module):
    """Deep Q-Network for approximating Q-values."""
    
    def __init__(self, obs_dim: int, action_dim: int, hidden_dims: list = [128, 128]):
        super().__init__()
        
        layers = []
        input_dim = obs_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
            ])
            input_dim = hidden_dim
        
        layers.append(nn.Linear(input_dim, action_dim))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class DQNAgent(Agent):
    """Deep Q-Network agent."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        self.obs_dim = config["obs_dim"]
        self.action_dim = config["action_dim"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Network parameters
        hidden_dims = config.get("hidden_dims", [128, 128])
        self.q_network = DQNNetwork(self.obs_dim, self.action_dim, hidden_dims).to(self.device)
        self.target_network = DQNNetwork(self.obs_dim, self.action_dim, hidden_dims).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # Training parameters
        self.lr = config.get("lr", 1e-3)
        self.gamma = config.get("gamma", 0.99)
        self.tau = config.get("tau", 0.005)  # Soft update parameter
        self.update_target_every = config.get("update_target_every", 1000)
        self.steps_since_update = 0
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=self.lr)
        
        # Experience replay
        buffer_size = config.get("buffer_size", 100000)
        use_prioritized = config.get("use_prioritized", False)
        
        if use_prioritized:
            self.replay_buffer = PrioritizedReplayBuffer(
                buffer_size,
                alpha=config.get("alpha", 0.6),
                beta=config.get("beta", 0.4)
            )
        else:
            self.replay_buffer = ReplayBuffer(buffer_size)
        
        # Exploration
        self.exploration = EpsilonGreedy(
            initial_epsilon=config.get("epsilon_start", 1.0),
            final_epsilon=config.get("epsilon_end", 0.01),
            decay_steps=config.get("epsilon_decay", 10000)
        )
        
        # Training state
        self.step_count = 0
        self.episode_count = 0
        
    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Select action using epsilon-greedy policy."""
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            q_values = self.q_network(obs_tensor)
            q_values = q_values.cpu().numpy().flatten()
        
        action = self.exploration.select_action(q_values, deterministic)
        
        if self.training:
            self.exploration.step()
            self.step_count += 1
        
        return np.array([action])
    
    def update(self, experience: Dict[str, Any]) -> Dict[str, float]:
        """Update Q-network with experience."""
        # Add experience to replay buffer
        if isinstance(self.replay_buffer, PrioritizedReplayBuffer):
            self.replay_buffer.add(experience)
        else:
            self.replay_buffer.add(experience)
        
        metrics = {}
        
        # Only update if we have enough experiences
        if len(self.replay_buffer) < self.config.get("batch_size", 64):
            return metrics
        
        batch_size = self.config.get("batch_size", 64)
        
        if isinstance(self.replay_buffer, PrioritizedReplayBuffer):
            experiences, indices, weights = self.replay_buffer.sample(batch_size)
            weights = torch.FloatTensor(weights).to(self.device)
        else:
            experiences = self.replay_buffer.sample(batch_size)
            weights = torch.ones(batch_size).to(self.device)
        
        # Prepare batch
        observations = torch.FloatTensor(np.stack([exp["obs"] for exp in experiences])).to(self.device)
        actions = torch.LongTensor(np.stack([exp["action"] for exp in experiences])).to(self.device)
        rewards = torch.FloatTensor(np.stack([exp["reward"] for exp in experiences])).to(self.device)
        next_observations = torch.FloatTensor(np.stack([exp["next_obs"] for exp in experiences])).to(self.device)
        dones = torch.FloatTensor(np.stack([exp["done"] for exp in experiences])).to(self.device)
        
        # Compute current Q-values
        current_q_values = self.q_network(observations).gather(1, actions.squeeze(-1)).squeeze(-1)
        
        # Compute target Q-values
        with torch.no_grad():
            next_q_values = self.target_network(next_observations).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Compute TD error
        td_errors = target_q_values - current_q_values
        
        # Weighted loss
        loss = (weights * td_errors.pow(2)).mean()
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # Update priorities if using prioritized replay
        if isinstance(self.replay_buffer, PrioritizedReplayBuffer):
            priorities = td_errors.abs().detach().cpu().numpy()
            self.replay_buffer.update_priorities(indices, priorities)
        
        # Update target network
        self.steps_since_update += 1
        if self.steps_since_update >= self.update_target_every:
            self._soft_update_target_network()
            self.steps_since_update = 0
        
        metrics["loss"] = loss.item()
        metrics["q_value"] = current_q_values.mean().item()
        metrics["td_error"] = td_errors.abs().mean().item()
        metrics["epsilon"] = self.exploration.get_epsilon()
        
        return metrics
    
    def _soft_update_target_network(self):
        """Soft update of target network parameters."""
        for target_param, param in zip(self.target_network.parameters(), self.q_network.parameters()):
            target_param.data.copy_(self.tau * param.data + (1.0 - self.tau) * target_param.data)
    
    def save(self, path: str) -> None:
        """Save agent state."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'q_network_state_dict': self.q_network.state_dict(),
            'target_network_state_dict': self.target_network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'step_count': self.step_count,
            'episode_count': self.episode_count,
            'config': self.config
        }, path)
    
    def load(self, path: str) -> None:
        """Load agent state."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.q_network.load_state_dict(checkpoint['q_network_state_dict'])
        self.target_network.load_state_dict(checkpoint['target_network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.step_count = checkpoint['step_count']
        self.episode_count = checkpoint['episode_count']