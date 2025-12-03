import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
from src.env.hpc_env import HPCEnv
import os

def env_creator(env_config):
    return HPCEnv(env_config)

def train_agent():
    # Initialize Ray
    ray.init(ignore_reinit_error=True)
    
    # Register Environment
    register_env("hpc_env", env_creator)
    
    # Configure PPO
    config = (
        PPOConfig()
        .environment("hpc_env", env_config={"max_steps": 1000})
        .framework("torch")
        .rollouts(num_rollout_workers=1)
        .training(
            model={"fcnet_hiddens": [256, 256]},
            lr=1e-4,
            train_batch_size=4000
        )
    )
    
    algo = config.build()
    
    print("Starting training...")
    for i in range(10): # Short training for demo
        result = algo.train()
        print(f"Iter: {i}, Reward: {result['env_runners']['episode_reward_mean']}")
        
    # Save checkpoint
    checkpoint_dir = algo.save_to_path(os.path.abspath("./checkpoints"))
    print(f"Checkpoint saved at {checkpoint_dir}")
    
    ray.shutdown()

if __name__ == "__main__":
    train_agent()
