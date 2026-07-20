import time
import numpy as np
import torch 
import gymnasium as gym 
from gymnasium.wrappers import RecordEpisodeStatistics
from gymnasium.vector import SyncVectorEnv


class RecordEpisodeVectorizedStatistics(RecordEpisodeStatistics):
    def __init__(self, env, deque_size = 100, num_rewards = 1):
        super().__init__(env, deque_size)
        self.num_rewards = num_rewards
        
    def reset(self, **kwargs):
        """Resets the environment using kwargs and resets the episode returns and lengths."""
        obs, info = super().reset(**kwargs)
        self.episode_start_times = np.full(
            self.num_envs, time.perf_counter(), dtype=np.float32
        )
        self.episode_returns = np.zeros((self.num_envs, self.num_rewards), dtype=np.float32)    
        self.episode_lengths = np.zeros(self.num_envs, dtype=np.int32)
        return obs, info
    
    def step(self, action):
        """Steps through the environment, recording the episode statistics."""
        (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        ) = self.env.step(action)
        assert isinstance(
            infos, dict
        ), f"`info` dtype is {type(infos)} while supported dtype is `dict`. This may be due to usage of other wrappers in the wrong order."
        self.episode_returns += rewards
        self.episode_lengths += 1
        dones = np.logical_or(terminations, truncations)
        num_dones = np.sum(dones)
        if num_dones:
            if "episode" in infos or "_episode" in infos:
                raise ValueError(
                    "Attempted to add episode stats when they already exist"
                )
            else:
                infos["episode"] = {
                    "r": np.where(dones, self.episode_returns, np.zeros_like(self.episode_returns)),
                    "l": np.where(dones, self.episode_lengths, 0),
                    "t": np.where(
                        dones,
                        np.round(time.perf_counter() - self.episode_start_times, 6),
                        0.0,
                    ),
                }
                if self.is_vector_env:
                    infos["_episode"] = np.where(dones, True, False)
            self.return_queue.extend(self.episode_returns[dones])
            self.length_queue.extend(self.episode_lengths[dones])
            self.episode_count += num_dones
            self.episode_lengths[dones] = 0
            self.episode_returns[dones] = np.zeros((self.num_envs, self.num_rewards), dtype=np.float32)
            self.episode_start_times[dones] = time.perf_counter()
        return (
            observations,
            rewards,
            terminations,
            truncations,
            infos,
        )
        
        

class SyncVectorRewardsEnv(SyncVectorEnv):
    def __init__(self, env_fns, observation_space = None, action_space = None, copy = True):
        super().__init__(env_fns, observation_space, action_space, copy)
        self.num_rewards = env_fns[0]().num_rewards
        self._rewards = np.zeros((self.num_envs, self.num_rewards), dtype=np.float64)


def proj_halfspace(d, g):
    val = g @ d 
    if val < 0:
        return d - val / (g @ g) * g
    else:
        return d 
    

def sop_dykstra(idx, G, device, check_conflict=True):
    """
    Project d onto the cone defined by gradient g of set G
    """
    dykstra_params = {
        'max_iter': 800,
        'tol': 1e-6,
    }
    
    d = G[idx].clone() 
    m = len(G)
    y = [torch.zeros_like(d).to(device) for _ in range(m)]

    if len(G) == 1: 
        return proj_halfspace(d, G[0])
    
    for it in range(dykstra_params['max_iter']):
        cI = 0
        d_prev = d.clone() 
        for i, g in enumerate(G):
            d_plus_y = d + y[i]
            d_new = proj_halfspace(d_plus_y, g)
            y_prev = y[i].clone()
            y[i] = d_plus_y - d_new 
            d = d_new 
            cI += torch.norm(y[i] - y_prev, p=2)
        if cI < dykstra_params['tol']:
            break 

    return d 

