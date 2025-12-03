import numpy as np
import dataclasses
from typing import List, Optional

@dataclasses.dataclass
class Job:
    job_id: int
    arrival_time: int
    duration: int
    cpu_req: int
    gpu_req: int
    mem_req: int  # in GB
    
    # Tracking
    start_time: Optional[int] = None
    completion_time: Optional[int] = None

class WorkloadGenerator:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.job_counter = 0

    def generate_job(self, current_time: int) -> Job:
        """Generates a single job with random requirements."""
        duration = self.rng.integers(5, 50)  # Job takes 5 to 50 time steps
        
        # Resource requirements (simplified distribution)
        # 30% small, 50% medium, 20% large
        r = self.rng.random()
        if r < 0.3:
            cpu = self.rng.integers(1, 4)
            gpu = 0
            mem = self.rng.integers(2, 8)
        elif r < 0.8:
            cpu = self.rng.integers(4, 16)
            gpu = self.rng.integers(0, 2)
            mem = self.rng.integers(8, 32)
        else:
            cpu = self.rng.integers(16, 64)
            gpu = self.rng.integers(1, 5)
            mem = self.rng.integers(32, 128)

        job = Job(
            job_id=self.job_counter,
            arrival_time=current_time,
            duration=duration,
            cpu_req=cpu,
            gpu_req=gpu,
            mem_req=mem
        )
        self.job_counter += 1
        return job

    def generate_workload(self, num_steps: int, arrival_rate: float = 0.5) -> List[Job]:
        """Pre-generates a workload for a simulation run."""
        jobs = []
        for t in range(num_steps):
            if self.rng.random() < arrival_rate:
                jobs.append(self.generate_job(t))
        return jobs
