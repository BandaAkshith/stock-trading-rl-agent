#!/usr/bin/env python3
"""
Example usage of RL agents with mock environment.
This demonstrates the API without requiring external dependencies.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def create_mock_environment():
    """Create a mock environment for demonstration."""
    class MockEnv:
        def __init__(self):
            self.observation_space = type('obj', (object,), {
                'shape': (10,)  # Mock observation dimension
            })()
            self.action_space = type('obj', (object,), {
                'n': 3  # Mock discrete action space
            })()
        
        def reset(self):
            import random
            return [random.random() for _ in range(10)], {}
        
        def step(self, action):
            import random
            obs = [random.random() for _ in range(10)]
            reward = random.uniform(-1, 1)
            done = random.random() > 0.95
            return obs, reward, done, False, {}
    
    return MockEnv()

def demonstrate_agent_creation():
    """Demonstrate creating agents with mock configuration."""
    print("Creating mock environment...")
    env = create_mock_environment()
    
    print(f"Observation space shape: {env.observation_space.shape}")
    print(f"Action space: {env.action_space.n} discrete actions")
    
    # Mock configurations
    dqn_config = {
        "obs_dim": env.observation_space.shape[0],
        "action_dim": env.action_space.n,
        "hidden_dims": [64, 64],
        "lr": 0.001,
        "gamma": 0.99,
        "batch_size": 32,
        "buffer_size": 1000,
        "epsilon_start": 1.0,
        "epsilon_end": 0.01,
        "epsilon_decay": 500,
    }
    
    ppo_config = {
        "obs_dim": env.observation_space.shape[0],
        "action_dim": env.action_space.n,
        "discrete": True,
        "hidden_dims": [64, 64],
        "lr": 0.0003,
        "gamma": 0.99,
        "batch_size": 256,
        "minibatch_size": 32,
        "ppo_epochs": 2,
    }
    
    ac_config = {
        "obs_dim": env.observation_space.shape[0],
        "action_dim": env.action_space.n,
        "discrete": True,
        "hidden_dims": [64, 64],
        "lr": 0.0003,
        "gamma": 0.99,
        "batch_size": 128,
    }
    
    print("\nAttempting to create agents...")
    
    try:
        from trading_env.rl import DQNAgent, PPOAgent, ActorCriticAgent
        
        # Note: This will fail due to missing torch, but demonstrates the API
        dqn_agent = DQNAgent(dqn_config)
        print("✓ DQN agent created")
        
        ppo_agent = PPOAgent(ppo_config)
        print("✓ PPO agent created")
        
        ac_agent = ActorCriticAgent(ac_config)
        print("✓ Actor-Critic agent created")
        
        return True
        
    except ImportError as e:
        print(f"⚠ Agent creation failed (expected due to missing dependencies): {e}")
        return False
    except Exception as e:
        print(f"✗ Unexpected error: {e}")
        return False

def demonstrate_utilities():
    """Demonstrate utility components."""
    print("\nTesting utility components...")
    
    try:
        # Test exploration strategies
        from trading_env.rl.exploration import EpsilonGreedy, OrnsteinUhlenbeckNoise
        import random
        
        # Mock numpy for testing
        class MockNumpy:
            @staticmethod
            def array(data):
                return data
            @staticmethod
            def argmax(data):
                return max(range(len(data)), key=lambda i: data[i])
            @staticmethod
            def randn(*args):
                if len(args) == 0:
                    return random.gauss(0, 1)
                return [random.gauss(0, 1) for _ in range(args[0])]
        
        # Replace numpy import temporarily
        import trading_env.rl.exploration
        original_np = trading_env.rl.exploration.np
        trading_env.rl.exploration.np = MockNumpy()
        
        # Test epsilon-greedy
        eg = EpsilonGreedy(initial_epsilon=1.0, final_epsilon=0.1, decay_steps=100)
        q_values = [1.0, 2.0, 0.5]
        action = eg.select_action(q_values)
        print(f"✓ Epsilon-greedy selected action: {action}")
        
        # Test OU noise
        ou = OrnsteinUhlenbeckNoise(action_dim=3)
        noise = ou.sample()
        print(f"✓ OU noise generated: {len(noise)} dimensions")
        
        # Restore numpy
        trading_env.rl.exploration.np = original_np
        
        # Test replay buffers
        from trading_env.rl.replay_buffer import ReplayBuffer, PrioritizedReplayBuffer
        
        buffer = ReplayBuffer(capacity=10)
        experience = {"obs": [1, 2, 3], "action": 0, "reward": 1.0}
        buffer.add(experience)
        print(f"✓ Replay buffer size: {len(buffer)}")
        
        pr_buffer = PrioritizedReplayBuffer(capacity=10)
        pr_buffer.add(experience)
        print(f"✓ Prioritized replay buffer size: {len(pr_buffer)}")
        
        return True
        
    except Exception as e:
        print(f"✗ Utility test failed: {e}")
        return False

def main():
    """Run the demonstration."""
    print("RL Agents API Demonstration")
    print("=" * 40)
    
    success1 = demonstrate_agent_creation()
    success2 = demonstrate_utilities()
    
    print("\n" + "=" * 40)
    if success1 and success2:
        print("🎉 API demonstration completed successfully!")
        print("\nNote: Full functionality requires installing dependencies:")
        print("  pip install torch gymnasium pandas numpy")
        print("\nThen run the full tests:")
        print("  python -m pytest tests/test_rl_agents.py -v")
        return 0
    else:
        print("⚠ Some components could not be tested due to missing dependencies")
        print("This is expected in the current environment.")
        return 0

if __name__ == "__main__":
    exit(main())