"""Check reward semantics, Gym API, archived rollout and contact termination."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from bootstrap import HERE, DEFAULT_CHECKPOINT, JOINT_LIMITS, read_config, verify_checkpoint
from environment import PPO12Env, PPO12Gym
from closing_speed import pair_cost
from trajectory import rollout, validate
import numpy as np
import mujoco as mj
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env


def main():
    torch.set_num_threads(1)
    config = read_config()
    settings = config["closing_speed"]
    assert pair_cost(.03, .15, "approach", settings) == 0.
    assert pair_cost(.005, -.15, "approach", settings) == 0.
    assert pair_cost(.005, 0., "approach", settings) == 0.
    np.testing.assert_allclose(pair_cost(.005, .15, "approach", settings), 1.)
    np.testing.assert_allclose(pair_cost(.0175, .15, "approach", settings), .25)
    gym_env = PPO12Gym(config, training=True)
    try:
        check_env(gym_env, warn=True, skip_render_check=True)
    finally:
        gym_env.close()
    verify_checkpoint(DEFAULT_CHECKPOINT)
    model = PPO.load(DEFAULT_CHECKPOINT, device="cpu")
    env = PPO12Env(config, training=False)
    try:
        obs,_ = env.reset(seed=85000)
        assert obs.shape == (97,) and env.action_space.shape == (6,)
        assert set(env.geometry.modules)==set(range(12)) and all(env.m.geom_type[g] == mj.mjtGeom.mjGEOM_MESH for g in env.geometry.robot)
        trace = rollout(env,85000,lambda _,obs:model.predict(obs,deterministic=True)[0],reward_names=env.reward_names,
                        extra_sample=lambda e:dict(obstacle_clearance_m=e.obstacle_clearance))
        metrics = validate(env,trace,JOINT_LIMITS)
        assert metrics["validated_success"] and metrics["collision_count"] == 0
        reference = dict(np.load(HERE/'reference/rollout.npz',allow_pickle=False))
        for key in ['q','dq','tip','time_s','goal','boxes']:
            np.testing.assert_allclose(trace[key],reference[key],atol=1e-8,rtol=0.)
        assert metrics['maximum_actuator_torque_nm']<=2 and metrics['maximum_estimated_torque_nm']<=2
        assert metrics['terminal_stop_verified'] is None
        np.testing.assert_allclose(trace['reward'],trace['reward_components'].sum(axis=1),atol=1e-8)
    finally:
        env.close()
    contact=PPO12Env(config,training=True)
    try:
        contact.reset(seed=85000)
        from collision import PLANE
        center=PLANE@contact.d.geom_xpos[contact.geometry.robot[-1]]
        contact.use_boxes(((*center,.06,.06,0.),))
        contact.set_state(contact.base_q)
        _,_,term,trunc,info=contact.step(contact.encode_position(contact.q))
        assert term and not trunc and info['status']=='collision' and not info['is_success']
        assert info['reward_components']['action']==0. and info['reward_components']['reward_obstacle_clearance']==0.
        np.testing.assert_allclose(info['reward_components']['collision'],0.,atol=1e-9)
    finally:
        contact.close()
    print(json.dumps(dict(reward_checks=True,gym_interface=True,stl_only_collision=True,
                          archived_trace_matches=True,training_contact_terminates=True,reference_metrics=metrics),indent=2))


if __name__=='__main__':main()
