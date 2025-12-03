import gymnasium as gym
import numpy as np
from gymnasium import spaces
from src.simulation.workload import WorkloadGenerator, Job

class HPCEnv(gym.Env):
    def __init__(self, config=None):
        config = config or {}
        self.total_cpu = config.get("total_cpu", 100)
        self.total_gpu = config.get("total_gpu", 8)
        self.total_mem = config.get("total_mem", 256)
        self.max_queue_size = config.get("max_queue_size", 10)
        self.max_steps = config.get("max_steps", 1000)
        
        self.workload_generator = WorkloadGenerator()
        
        # Action: Select a job index from the queue (0 to max_queue_size-1) or Wait (max_queue_size)
        self.action_space = spaces.Discrete(self.max_queue_size + 1)
        
        # Observation: 
        # Cluster State: [free_cpu, free_gpu, free_mem] (3)
        # Queue State: max_queue_size * [cpu, gpu, mem, duration, wait_time] (5)
        self.job_feat_dim = 5
        self.obs_dim = 3 + self.max_queue_size * self.job_feat_dim
        
        self.observation_space = spaces.Box(
            low=0, high=1000, shape=(self.obs_dim,), dtype=np.float32
        )
        
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.workload_generator = WorkloadGenerator(seed=seed if seed else 42)
        
        # Cluster State
        self.free_cpu = self.total_cpu
        self.free_gpu = self.total_gpu
        self.free_mem = self.total_mem
        
        self.running_jobs = [] # List of Job objects
        self.job_queue = []    # List of Job objects
        
        # Pre-generate some initial jobs? Or generate on fly.
        # Let's generate on fly in step()
        
        return self._get_obs(), {}

    def _get_obs(self):
        # 1. Cluster State
        cluster_state = np.array([self.free_cpu, self.free_gpu, self.free_mem], dtype=np.float32)
        
        # 2. Queue State
        queue_state = np.zeros(self.max_queue_size * self.job_feat_dim, dtype=np.float32)
        
        for i, job in enumerate(self.job_queue[:self.max_queue_size]):
            wait_time = self.current_step - job.arrival_time
            feat = np.array([job.cpu_req, job.gpu_req, job.mem_req, job.duration, wait_time])
            start_idx = i * self.job_feat_dim
            queue_state[start_idx : start_idx + self.job_feat_dim] = feat
            
        return np.concatenate([cluster_state, queue_state])

    def step(self, action):
        reward = 0
        terminated = False
        truncated = False
        info = {}
        
        # 1. Handle New Arrivals
        # Simple probabilistic arrival
        if self.workload_generator.rng.random() < 0.5:
            new_job = self.workload_generator.generate_job(self.current_step)
            self.job_queue.append(new_job)

        # 2. Execute Action
        if action < len(self.job_queue):
            # Try to schedule job at index 'action'
            job_to_schedule = self.job_queue[action]
            
            if (job_to_schedule.cpu_req <= self.free_cpu and 
                job_to_schedule.gpu_req <= self.free_gpu and 
                job_to_schedule.mem_req <= self.free_mem):
                
                # Allocation successful
                self.free_cpu -= job_to_schedule.cpu_req
                self.free_gpu -= job_to_schedule.gpu_req
                self.free_mem -= job_to_schedule.mem_req
                
                job_to_schedule.start_time = self.current_step
                self.running_jobs.append(job_to_schedule)
                self.job_queue.pop(action)
                
                # Reward for scheduling? Maybe small positive or just avoid penalty
                reward += 1 
            else:
                # Invalid action (insufficient resources)
                # Penalty?
                reward -= 0.1
        else:
            # Action was Wait
            pass

        # 3. Update Running Jobs
        # Decrement duration, release resources if done
        still_running = []
        for job in self.running_jobs:
            job.duration -= 1
            if job.duration <= 0:
                # Job done
                self.free_cpu += job.cpu_req
                self.free_gpu += job.gpu_req
                self.free_mem += job.mem_req
                job.completion_time = self.current_step
                # Bonus for completion?
                reward += 2
            else:
                still_running.append(job)
        self.running_jobs = still_running

        # 4. Calculate Reward (Latency Penalty)
        # Penalize for every job waiting in queue
        reward -= 0.01 * len(self.job_queue)

        # 5. Check Termination
        self.current_step += 1
        if self.current_step >= self.max_steps:
            truncated = True

        return self._get_obs(), reward, terminated, truncated, info
