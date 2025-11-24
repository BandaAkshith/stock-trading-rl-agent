import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from typing import Any, Dict, Optional, Tuple
import os

from .agent import Agent
from .exploration import OrnsteinUhlenbeckNoise


class ActorCriticNetwork(nn.Module):
    """Actor-Critic network with separate actor and critic heads."""
    
    def __init__(
        self, 
        obs_dim: int, 
        action_dim: int, 
        hidden_dims: list = [128, 128],
        discrete: bool = True
    ):
        super().__init__()
        
        self.discrete = discrete
        self.action_dim = action_dim
        
        # Shared feature extractor
        layers = []
        input_dim = obs_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
            ])
            input_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        # Actor network
        actor_layers = []
        for hidden_dim in hidden_dims:
            actor_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
            ])
            input_dim = hidden_dim
        
        if discrete:
            actor_layers.append(nn.Linear(input_dim, action_dim))
        else:
            actor_layers.append(nn.Linear(input_dim, action_dim))
            actor_layers.append(nn.Tanh())  # Bound actions to [-1, 1]
        
        self.actor = nn.Sequential(*actor_layers)
        
        # Critic network
        critic_layers = []
        input_dim = obs_dim
        
        for hidden_dim in hidden_dims:
            critic_layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
            ])
            input_dim = hidden_dim
        
        critic_layers.append(nn.Linear(input_dim, 1))
        
        self.critic = nn.Sequential(*critic_layers)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning action and value."""
        features = self.feature_extractor(x)
        action = self.actor(features)
        value = self.critic(x).squeeze(-1)
        return action, value
    
    def get_action(self, x: torch.Tensor, deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get action and value."""
        action_logits, value = self.forward(x)
        
        if self.discrete:
            if deterministic:
                action = torch.argmax(action_logits, dim=-1)
            else:
                action_dist = torch.distributions.Categorical(logits=action_logits)
                action = action_dist.sample()
        else:
            if deterministic:
                action = action_logits
            else:
                # Add exploration noise for continuous actions
                action = action_logits
        
        return action, value


class ActorCriticAgent(Agent):
    """Actor-Critic agent using policy gradient and value function learning."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        self.obs_dim = config["obs_dim"]
        self.action_dim = config["action_dim"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Check if discrete action space
        self.discrete = config.get("discrete", True)
        
        # Network parameters
        hidden_dims = config.get("hidden_dims", [128, 128])
        self.network = ActorCriticNetwork(
            self.obs_dim, 
            self.action_dim, 
            hidden_dims, 
            self.discrete
        ).to(self.device)
        
        # Training parameters
        self.lr = config.get("lr", 3e-4)
        self.gamma = config.get("gamma", 0.99)
        self.entropy_coef = config.get("entropy_coef", 0.01)
        self.value_coef = config.get("value_coef", 0.5)
        self.max_grad_norm = config.get("max_grad_norm", 0.5)
        
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.lr)
        
        # Exploration for continuous actions
        if not self.discrete:
            self.noise = OrnsteinUhlenbeckNoise(
                action_dim=self.action_dim,
                theta=config.get("noise_theta", 0.15),
                sigma=config.get("noise_sigma", 0.2),
                dt=config.get("noise_dt", 1e-2)
            )
        
        # Experience storage for on-policy learning
        self.memory = []
        
        # Training state
        self.step_count = 0
        self.episode_count = 0
        self.update_count = 0
    
    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Select action using current policy."""
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action, _ = self.network.get_action(obs_tensor, deterministic)
        
        action_np = action.cpu().numpy().flatten()
        
        # Add exploration noise for continuous actions during training
        if not self.discrete and self.training and not deterministic:
            noise = self.noise.sample()
            action_np = np.clip(action_np + noise, -1.0, 1.0)
        
        return action_np
    
    def update(self, experience: Dict[str, Any]) -> Dict[str, float]:
        """Store experience and update policy (if enough data)."""
        self.memory.append(experience)
        
        metrics = {}
        
        # Update if we have enough experiences
        batch_size = self.config.get("batch_size", 512)
        if len(self.memory) >= batch_size:
            metrics = self._update_policy()
            self.memory.clear()
            self.update_count += 1
        
        return metrics
    
    def _update_policy(self) -> Dict[str, float]:
        """Update policy using Actor-Critic algorithm."""
        # Prepare data
        observations = torch.FloatTensor(np.stack([exp["obs"] for exp in self.memory])).to(self.device)
        actions = torch.FloatTensor(np.stack([exp["action"] for exp in self.memory])).to(self.device)
        rewards = torch.FloatTensor(np.stack([exp["reward"] for exp in self.memory])).to(self.device)
        next_observations = torch.FloatTensor(np.stack([exp["next_obs"] for exp in self.memory])).to(self.device)
        dones = torch.FloatTensor(np.stack([exp["done"] for exp in self.memory])).to(self.device)
        
        # Convert actions to long for discrete case
        if self.discrete:
            actions = actions.long().squeeze(-1)
        
        # Compute returns and advantages
        with torch.no_grad():
            values = self.network.critic(observations).squeeze(-1)
            next_values = self.network.critic(next_observations).squeeze(-1)
            
            returns = torch.zeros_like(rewards)
            advantages = torch.zeros_like(rewards)
            
            # Bootstrap from last value if episode not done
            for t in reversed(range(len(rewards))):
                if t == len(rewards) - 1:
                    returns[t] = rewards[t] + self.gamma * next_values[t] * (1 - dones[t])
                else:
                    returns[t] = rewards[t] + self.gamma * returns[t + 1] * (1 - dones[t])
            
            advantages = returns - values
        
        # Get current policy outputs
        action_logits, current_values = self.network.forward(observations)
        
        # Compute policy loss
        if self.discrete:
            action_dist = torch.distributions.Categorical(logits=action_logits)
            log_probs = action_dist.log_prob(actions)
            entropy = action_dist.entropy()
        else:
            # For continuous actions, use Gaussian distribution
            action_std = torch.ones_like(action_logits) * 0.1  # Fixed std for simplicity
            action_dist = torch.distributions.Normal(action_logits, action_std)
            log_probs = action_dist.log_prob(actions).sum(dim=-1)
            entropy = action_dist.entropy().sum(dim=-1)
        
        # Policy gradient loss
        policy_loss = -(log_probs * advantages.detach()).mean()
        
        # Value loss
        value_loss = F.mse_loss(current_values, returns.detach())
        
        # Entropy loss for exploration
        entropy_loss = -entropy.mean()
        
        # Total loss
        total_loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
        
        # Optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
        self.optimizer.step()
        
        return {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy_loss": entropy_loss.item(),
            "returns_mean": returns.mean().item(),
            "advantages_mean": advantages.mean().item(),
            "entropy_mean": entropy.mean().item(),
        }
    
    def save(self, path: str) -> None:
        """Save agent state."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'step_count': self.step_count,
            'episode_count': self.episode_count,
            'update_count': self.update_count,
            'config': self.config
        }, path)
    
    def load(self, path: str) -> None:
        """Load agent state."""
        checkpoint = torch.load(path, map_location=self.device)
        
        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.step_count = checkpoint['step_count']
        self.episode_count = checkpoint['episode_count']
        self.update_count = checkpoint.get('update_count', 0)