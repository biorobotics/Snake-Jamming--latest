"""Fine-tune the archived initialization using the PPO1.2 stable protocol."""
import argparse
import csv
from functools import partial
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv
from bootstrap import DEFAULT_CONFIG, DEFAULT_INITIAL, read_config, sha256, HERE
from environment import PPO12Gym
from evaluate import run_episode


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def append_csv(path, rows):
    if not rows:
        return
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


def make_training_env(config):
    return Monitor(PPO12Gym(config, training=True))


class Progress(BaseCallback):
    def __init__(self, config, out, interval):
        super().__init__()
        self.config, self.out, self.interval = config, out, interval
        self.best = (-1, -float("inf"))
        self.episode = 0

    def _on_training_start(self):
        self.components = [dict() for _ in range(self.training_env.num_envs)]

    def _on_step(self):
        rows = []
        for index, info in enumerate(self.locals["infos"]):
            total = self.components[index]
            for key, value in info["reward_components"].items():
                total[key] = total.get(key, 0.) + value
            if "episode" in info:
                self.episode += 1
                np.testing.assert_allclose(sum(total.values()), info["episode"]["r"], atol=1e-5)
                rows.append(dict(episode=self.episode, steps=self.num_timesteps,
                                 episode_return=info["episode"]["r"], episode_length=info["episode"]["l"],
                                 status=info["status"], success=info["is_success"],
                                 **{"reward_" + key: value for key, value in total.items()}))
                self.components[index] = {}
        append_csv(self.out / "episodes.csv", rows)
        if self.num_timesteps % self.interval == 0:
            env, _, metrics = run_episode(self.model, self.config, self.config["evaluation_seed"])
            try:
                row = dict(steps=self.num_timesteps, success=metrics["validated_success"],
                           distance_m=metrics["final_goal_error_m"], status=metrics["status"])
                append_csv(self.out / "validation.csv", [row])
                score = (int(metrics["validated_success"]), -metrics["final_goal_error_m"])
                if score > self.best:
                    self.best = score
                    self.model.save(self.out / "best.zip")
                    write_json(self.out / "best_validation.json", row)
                self.model.save(self.out / "last.zip")
                write_json(self.out / "status.json", dict(state="training", **row))
            finally:
                env.close()
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--initial", type=Path, default=DEFAULT_INITIAL)
    parser.add_argument("--steps", type=int, default=262144)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = read_config(args.config)
    config["seed"] = args.seed
    options = config["ppo"]
    stride = options["workers"] * options["n_steps"]
    if args.steps < stride or args.steps % stride:
        parser.error(f"--steps must be a positive multiple of {stride}")
    if args.initial.resolve() == DEFAULT_INITIAL.resolve():
        expected = json.loads((HERE / "PROVENANCE.json").read_text())["initial_checkpoint_sha256"]
        if sha256(args.initial) != expected:
            raise ValueError("Bundled initialization checksum mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "config.json", config)
    write_json(args.out / "initialization.json", dict(checkpoint_sha256=sha256(args.initial), seed=args.seed,
                                                    requested_steps=args.steps, purpose="single-obstacle PPO1.2 fine-tuning"))
    vec = SubprocVecEnv([partial(make_training_env, config)] * options["workers"], start_method="spawn")
    try:
        params = {key: options[key] for key in ("n_steps", "batch_size", "n_epochs", "learning_rate", "gamma", "gae_lambda")}
        model = PPO.load(args.initial, env=vec, device="cpu", seed=args.seed, **params)
        vec.seed(args.seed)
        before = torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach().clone()
        model.set_logger(configure(str(args.out / "logs"), ["csv"]))
        callback = Progress(config, args.out, min(options["evaluation_interval"], args.steps))
        model.learn(args.steps, callback=callback, log_interval=1)
        assert model.num_timesteps == args.steps
        delta = float(torch.linalg.vector_norm(torch.nn.utils.parameters_to_vector(model.policy.parameters()).detach()-before))
        assert delta > 0
        model.save(args.out / "final.zip")
        write_json(args.out / "complete.json", dict(state="complete", steps=args.steps, episodes=callback.episode,
                                                   parameter_delta_l2=delta, final_checkpoint_sha256=sha256(args.out / "final.zip")))
    finally:
        vec.close()


if __name__ == "__main__":
    main()
