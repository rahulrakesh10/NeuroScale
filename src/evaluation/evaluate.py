import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
from src.env.hpc_env import HPCEnv
import numpy as np
import os

def env_creator(env_config):
    return HPCEnv(env_config)

def run_episode(agent, env, mode="rl"):
    obs, _ = env.reset(seed=42)
    done = False
    total_reward = 0
    steps = 0
    
    while not done:
        if mode == "rl":
            action = agent.compute_single_action(obs)
        else:
            # Random baseline
            action = env.action_space.sample()
            
        obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
        steps += 1
        
    return total_reward

def evaluate():
    ray.init(ignore_reinit_error=True)
    register_env("hpc_env", env_creator)
    
    # Load Agent (Assuming checkpoint exists, otherwise train briefly)
    # For this script, we'll just train a fresh one briefly if no checkpoint provided
    # In real scenario, load from checkpoint.
    
    config = (
        PPOConfig()
        .environment("hpc_env", env_config={"max_steps": 1000})
        .framework("torch")
        .rollouts(num_rollout_workers=1)
    )
    agent = config.build()
    
    # Train briefly to have a non-random agent
    print("Training agent for evaluation...")
    for _ in range(5):
        agent.train()
        
    env = HPCEnv({"max_steps": 1000})
    
    # Evaluate RL
    rl_reward = run_episode(agent, env, mode="rl")
    print(f"RL Agent Reward: {rl_reward}")
    
    # Evaluate Random
    random_reward = run_episode(None, env, mode="random")
    print(f"Random Agent Reward: {random_reward}")
    
    improvement = ((rl_reward - random_reward) / abs(random_reward)) * 100
    print(f"Improvement: {improvement:.2f}%")
    
    ray.shutdown()

if __name__ == "__main__":
    evaluate()
