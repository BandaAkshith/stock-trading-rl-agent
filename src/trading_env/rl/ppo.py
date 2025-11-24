import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from typing import Any, Dict, List, Optional, Tuple
import os

from .agent import Agent


class PPONetwork(nn.Module):
    """Actor-Critic network for PPO."""
    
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
        
        # Shared layers
        layers = []
        input_dim = obs_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.Tanh(),
            ])
            input_dim = hidden_dim
        
        self.shared_layers = nn.Sequential(*layers)
        
        # Actor head
        if discrete:
            self.action_head = nn.Linear(input_dim, action_dim)
        else:
            self.action_head = nn.Linear(input_dim, action_dim)
            self.log_std = nn.Parameter(torch.zeros(action_dim))
        
        # Critic head
        self.value_head = nn.Linear(input_dim, 1)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning action distribution and value."""
        shared_features = self.shared_layers(x)
        
        if self.discrete:
            action_logits = self.action_head(shared_features)
            action_dist = torch.distributions.Categorical(logits=action_logits)
        else:
            action_mean = self.action_head(shared_features)
            action_dist = torch.distributions.Normal(
                action_mean, torch.exp(self.log_std)
            )
        
        value = self.value_head(shared_features).squeeze(-1)
        
        return action_dist, value
    
    def get_action_and_value(self, x: torch.Tensor, action: Optional[torch.Tensor] = None):
        """Get action, log probability, entropy, and value."""
        action_dist, value = self.forward(x)
        
        if action is None:
            action = action_dist.sample()
        
        if self.discrete:
            log_prob = action_dist.log_prob(action)
        else:
            log_prob = action_dist.log_prob(action).sum(dim=-1)
        
        entropy = action_dist.entropy()
        
        if self.discrete:
            entropy = entropy
        else:
            entropy = entropy.sum(dim=-1)
        
        return action, log_prob, entropy, value


class PPOAgent(Agent):
    """Proximal Policy Optimization agent."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        
        self.obs_dim = config["obs_dim"]
        self.action_dim = config["action_dim"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Check if discrete action space
        self.discrete = config.get("discrete", True)
        
        # Network parameters
        hidden_dims = config.get("hidden_dims", [128, 128])
        self.network = PPONetwork(
            self.obs_dim, 
            self.action_dim, 
            hidden_dims, 
            self.discrete
        ).to(self.device)
        
        # Training parameters
        self.lr = config.get("lr", 3e-4)
        self.gamma = config.get("gamma", 0.99)
        self.gae_lambda = config.get("gae_lambda", 0.95)
        self.clip_epsilon = config.get("clip_epsilon", 0.2)
        self.entropy_coef = config.get("entropy_coef", 0.01)
        self.value_coef = config.get("value_coef", 0.5)
        self.max_grad_norm = config.get("max_grad_norm", 0.5)
        
        self.optimizer = optim.Adam(self.network.parameters(), lr=self.lr)
        
        # PPO-specific parameters
        self.update_epochs = config.get("update_epochs", 4)
        self.minibatch_size = config.get("minibatch_size", 64)
        self.ppo_epochs = config.get("ppo_epochs", 10)
        
        # Experience storage
        self.memory = []
        
        # Training state
        self.step_count = 0
        self.episode_count = 0
        self.update_count = 0
    
    def act(self, observation: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """Select action using current policy."""
        obs_tensor = torch.FloatTensor(observation).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            if deterministic:
                action_dist, _ = self.network(obs_tensor)
                if self.discrete:
                    action = torch.argmax(action_dist.probs, dim=-1)
                else:
                    action = action_dist.mean
            else:
                action, _, _, _ = self.network.get_action_and_value(obs_tensor)
        
        return action.cpu().numpy().flatten()
    
    def update(self, experience: Dict[str, Any]) -> Dict[str, float]:
        """Store experience and update policy (if enough data)."""
        self.memory.append(experience)
        
        metrics = {}
        
        # Update if we have enough experiences
        batch_size = self.config.get("batch_size", 2048)
        if len(self.memory) >= batch_size:
            metrics = self._update_policy()
            self.memory.clear()
            self.update_count += 1
        
        return metrics
    
    def _update_policy(self) -> Dict[str, float]:
        """Update policy using PPO algorithm."""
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
            values = self.network.get_action_and_value(observations)[3]
            next_values = self.network.get_action_and_value(next_observations)[3]
            
            returns = torch.zeros_like(rewards)
            advantages = torch.zeros_like(rewards)
            
            last_gae = 0
            for t in reversed(range(len(rewards))):
                if t == len(rewards) - 1:
                    next_value = next_values[t]
                else:
                    next_value = values[t + 1]
                
                delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
                advantages[t] = last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
                returns[t] = advantages[t] + values[t]
            
            # Normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # PPO update
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy_loss = 0
        
        batch_size = len(observations)
        for _ in range(self.ppo_epochs):
            # Shuffle indices
            indices = torch.randperm(batch_size)
            
            for start in range(0, batch_size, self.minibatch_size):
                end = start + self.minibatch_size
                mb_indices = indices[start:end]
                
                mb_observations = observations[mb_indices]
                mb_actions = actions[mb_indices]
                mb_returns = returns[mb_indices]
                mb_advantages = advantages[mb_indices]
                
                # Get current policy outputs
                _, new_log_probs, entropy, new_values = self.network.get_action_and_value(
                    mb_observations, mb_actions
                )
                
                # Compute ratio
                with torch.no_grad():
                    _, old_log_probs, _, _ = self.network.get_action_and_value(
                        mb_observations, mb_actions
                    )
                
                ratio = torch.exp(new_log_probs - old_log_probs)
                
                # Policy loss
                surr1 = ratio * mb_advantages
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * mb_advantages
                policy_loss = -torch.min(surr1, surr2).mean()
                
                # Value loss
                value_loss = F.mse_loss(new_values, mb_returns)
                
                # Entropy loss
                entropy_loss = -entropy.mean()
                
                # Total loss
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                # Optimize
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.max_grad_norm)
                self.optimizer.step()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy_loss += entropy_loss.item()
        
        n_updates = self.ppo_epochs * (batch_size // self.minibatch_size)
        
        return {
            "policy_loss": total_policy_loss / n_updates,
            "value_loss": total_value_loss / n_updates,
            "entropy_loss": total_entropy_loss / n_updates,
            "returns_mean": returns.mean().item(),
            "advantages_mean": advantages.mean().item(),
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