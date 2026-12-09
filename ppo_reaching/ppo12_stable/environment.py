"""Registered PPO1.2 reward and first-contact training termination."""
from copy import deepcopy
import gymnasium as gym
import numpy as np
from bootstrap import read_config, verify_assets
from reaching_env import ReachingEnv
from trajectory import REWARD_NAMES
from closing_speed import ClosingSpeed


class PPO12Env(ReachingEnv):
    def __init__(self, config=None, phase="B_single", *, training=False):
        config = deepcopy(read_config() if config is None else config)
        # The archived training simulates the full control interval, accumulates
        # contact duration and then ends that episode at its first contact step.
        config["allow_obstacle_contact"] = bool(training)
        super().__init__(config, phase)
        verify_assets()
        self.closing_speed = ClosingSpeed(self.m, config["closing_speed"])

    @property
    def reward_names(self):
        return (*REWARD_NAMES, "reward_obstacle_clearance", "approach_velocity")

    @property
    def obstacle_clearance(self):
        return float(np.min(self.link_clearance))

    def step(self, action):
        approach_cost = self.closing_speed.cost(self)
        obs, reward, terminated, truncated, info = super().step(action)
        components, flags = info["reward_components"], info["termination_flags"]
        components["reward_obstacle_clearance"] = 0.
        obstacle_contact = bool(flags.get("collision") or info.get("obstacle_contact_s", 0.) > 0.)
        if obstacle_contact and not flags.get("self_collision"):
            if info["is_success"]:
                reward -= components["success"]
                components["success"] = 0.
            info.update(status="collision", is_success=False)
            terminated, truncated = True, False
        # Remove obstacle contact cost only. Self-collision / other failures
        # keep their original terms. Strict evaluation also refunds event cost.
        if "obstacle_contact_s" in info:
            refund = self.spec["reward"]["obstacle_contact_cost_per_s"] * info["obstacle_contact_s"]
        else:
            refund = self.spec["reward"]["collision"] * int(bool(flags.get("collision")) and not flags.get("self_collision"))
        components["collision"] += refund
        components["approach_velocity"] = -approach_cost
        reward += refund - approach_cost
        np.testing.assert_allclose(reward, sum(components.values()), atol=1e-9, rtol=0.)
        return obs, float(reward), terminated, truncated, info


class PPO12Gym(gym.Env):
    """Keep the legacy config-valued simulator spec behind a standard Gym API."""
    def __init__(self, config=None, phase="B_single", *, training=True):
        self.inner = PPO12Env(config, phase, training=training)
        self.observation_space = self.inner.observation_space
        self.action_space = self.inner.action_space

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self.inner.reset(seed=seed, options=options)

    def step(self, action):
        return self.inner.step(action)

    def close(self):
        self.inner.close()
