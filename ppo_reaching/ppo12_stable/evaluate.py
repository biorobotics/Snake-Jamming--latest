"""Evaluate the bundled stable policy or a supplied PPO1.2 checkpoint."""
import argparse
from pathlib import Path
import json
import torch
import numpy as np
from stable_baselines3 import PPO
from bootstrap import DEFAULT_CHECKPOINT, DEFAULT_CONFIG, JOINT_LIMITS, read_config, verify_checkpoint, sha256
from environment import PPO12Env
from trajectory import rollout, validate


def run_episode(model, config, seed, scene=None):
    settings = dict(config)
    if scene is not None:
        settings.update(initial_q_rad=scene["initial_q"], target_witness_rad=scene["target_witness"])
    env = PPO12Env(settings, training=False)
    try:
        if scene is not None:
            env.task_boxes = tuple(tuple(box) for box in scene["boxes"])
            env.reset(seed=seed)
            np.testing.assert_allclose(env.goal, scene["goal"], atol=1e-10, rtol=0.)
        trace = rollout(env, seed, lambda _, obs: model.predict(obs, deterministic=True)[0],
                        reward_names=env.reward_names,
                        extra_sample=lambda state: {"obstacle_clearance_m": state.obstacle_clearance})
        metrics = validate(env, trace, JOINT_LIMITS)
        metrics.update(episode_return=float(trace["reward"].sum()), reward_names=list(env.reward_names),
                       endpoint_speed_is_success_criterion=False)
        return env, trace, metrics
    except Exception:
        env.close()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--maps", type=Path, help="Optional maps from the portable reaching map generator")
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    verify_checkpoint(args.checkpoint)
    config = read_config(args.config)
    model = PPO.load(args.checkpoint, device="cpu")
    if args.maps:
        data = json.loads(args.maps.read_text())
        scenes = data.get("scenes", data) if isinstance(data, dict) else data
        if isinstance(scenes, dict):
            scenes = [dict(value, id=key) for key, value in scenes.items()]
    else:
        scenes = [None]
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, scene in enumerate(scenes):
        case = args.out / (scene.get("id", f"map_{i:03d}") if scene else "reference")
        case.mkdir(parents=True, exist_ok=True)
        env, trace, metrics = run_episode(model, config, config["evaluation_seed"], scene)
        try:
            np.savez_compressed(case / "rollout.npz", **trace)
            metrics["checkpoint_sha256"] = sha256(args.checkpoint)
            (case / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
            if args.render:
                from render_rollout import record
                trace["ablation_group"] = np.array("PPO1.2 stable")
                record(env, trace, case / "replay", config["video"])
            rows.append(metrics)
        finally:
            env.close()
    summary = dict(maps=len(rows), successes=sum(r["validated_success"] for r in rows),
                   success_rate=float(np.mean([r["validated_success"] for r in rows])),
                   checkpoint_sha256=sha256(args.checkpoint))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
