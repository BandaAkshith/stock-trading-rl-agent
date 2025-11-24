#!/usr/bin/env python3
"""
Basic smoke test for RL agents without external dependencies.
This test verifies the basic structure and imports.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

def test_basic_imports():
    """Test that all RL modules can be imported."""
    try:
        # Test individual components
        from trading_env.rl.agent import Agent
        from trading_env.rl.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
        from trading_env.rl.normalization import ObservationNormalizer, RewardNormalizer
        from trading_env.rl.exploration import EpsilonGreedy, OrnsteinUhlenbeckNoise
        print("✓ All utility modules imported successfully")
        
        # Test agent classes (without instantiating)
        from trading_env.rl.dqn import DQNAgent
        from trading_env.rl.ppo import PPOAgent
        from trading_env.rl.actor_critic import ActorCriticAgent
        print("✓ All agent classes imported successfully")
        
        # Test main module import
        from trading_env.rl import (
            Agent, DQNAgent, PPOAgent, ActorCriticAgent,
            ReplayBuffer, PrioritizedReplayBuffer,
            ObservationNormalizer, RewardNormalizer,
            EpsilonGreedy, OrnsteinUhlenbeckNoise
        )
        print("✓ Main RL module imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False

def test_agent_interface():
    """Test that agents implement the required interface."""
    try:
        from trading_env.rl.agent import Agent
        from abc import ABC
        
        # Check that Agent is abstract
        assert issubclass(Agent, ABC), "Agent should be abstract base class"
        
        # Check required methods exist
        required_methods = ['act', 'update', 'save', 'load']
        for method in required_methods:
            assert hasattr(Agent, method), f"Agent missing method: {method}"
        
        print("✓ Agent interface is correct")
        return True
        
    except Exception as e:
        print(f"✗ Agent interface test failed: {e}")
        return False

def test_replay_buffer():
    """Test replay buffer functionality."""
    try:
        from trading_env.rl.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
        
        # Test basic replay buffer
        buffer = ReplayBuffer(capacity=10)
        experience = {"obs": [1, 2, 3], "action": 0, "reward": 1.0}
        buffer.add(experience)
        assert len(buffer) == 1, "Buffer should have 1 experience"
        
        # Test prioritized replay buffer
        pr_buffer = PrioritizedReplayBuffer(capacity=10)
        pr_buffer.add(experience)
        assert len(pr_buffer) == 1, "Prioritized buffer should have 1 experience"
        
        print("✓ Replay buffers work correctly")
        return True
        
    except Exception as e:
        print(f"✗ Replay buffer test failed: {e}")
        return False

def test_exploration():
    """Test exploration strategies."""
    try:
        import numpy as np
        from trading_env.rl.exploration import EpsilonGreedy, OrnsteinUhlenbeckNoise
        
        # Test epsilon-greedy
        eg = EpsilonGreedy(initial_epsilon=1.0, final_epsilon=0.1, decay_steps=100)
        q_values = np.array([1.0, 2.0, 0.5])
        action = eg.select_action(q_values)
        assert 0 <= action < len(q_values), "Action should be valid"
        
        # Test OU noise
        ou = OrnsteinUhlenbeckNoise(action_dim=3)
        noise = ou.sample()
        assert noise.shape == (3,), "Noise should have correct shape"
        
        print("✓ Exploration strategies work correctly")
        return True
        
    except Exception as e:
        print(f"✗ Exploration test failed: {e}")
        return False

def test_normalization():
    """Test normalization utilities."""
    try:
        import numpy as np
        from trading_env.rl.normalization import ObservationNormalizer, RewardNormalizer
        
        # Test observation normalizer
        obs_norm = ObservationNormalizer(shape=(4,))
        obs = np.random.randn(4)
        obs_norm.update(obs)
        normalized = obs_norm.normalize(obs)
        assert normalized.shape == (4,), "Normalized observation should have correct shape"
        
        # Test reward normalizer
        reward_norm = RewardNormalizer()
        reward_norm.update(1.0)
        normalized_reward = reward_norm.normalize(0.5)
        assert isinstance(normalized_reward, float), "Normalized reward should be float"
        
        print("✓ Normalization utilities work correctly")
        return True
        
    except Exception as e:
        print(f"✗ Normalization test failed: {e}")
        return False

def main():
    """Run all smoke tests."""
    print("Running RL agents smoke tests...")
    print("=" * 50)
    
    tests = [
        test_basic_imports,
        test_agent_interface,
        test_replay_buffer,
        test_exploration,
        test_normalization,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 All smoke tests passed!")
        return 0
    else:
        print("❌ Some tests failed!")
        return 1

if __name__ == "__main__":
    exit(main())