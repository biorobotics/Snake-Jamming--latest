# PPO1.2 stable

The registered single-obstacle PPO1.2 checkpoint, its exact configuration, and portable training / evaluation entry points. This module reuses the repository's existing BINSAT-derived MuJoCo model and STL. The earlier PPO module and checkpoint remain available in the parent directory.

## Run the bundled checkpoint

From the repository root, use Python 3.10 and the existing pinned dependencies:

```sh
python -m pip install -r ppo_reaching/requirements.txt
python ppo_reaching/ppo12_stable/evaluate.py --out results/ppo12/reference --render
```

For a headless Linux machine, set `MUJOCO_GL=egl`. Evaluation writes actual joint / command / velocity / Newton–Euler / actuator-torque trajectories, per-episode metrics, and optional MP4 rendering. Input and output paths work from an unrelated current directory when the script is invoked by its full path.

The bundled checkpoint reproduces the archived reference reaching motion: **2.06 s**, **1.9365 cm** final error, **zero collisions**, **1.5895 N·m** peak actuator torque and **1.6621 N·m** peak Newton–Euler torque. This is one illustrative fixed-map execution, not a generalization success-rate estimate. The checkpoint SHA256 is `8cda003df0b8c0228ccfba98176f8c8f5f15a5a781538db1802955067edac4c2`.

## Model and control

- 12 modules, 6 active planar joints; fixed pivot, zero gravity; `(L,T)=(-world Z,+world X)`.
- 97 observations and six normalized absolute joint-position actions. Commands use physical joint limits and a 0.05 rad servo error cap. PPO does not apply the BINSAT alternating output sign map.
- 500 Hz physics, 50 Hz control, 30 s episode cap.
- 2 N·m actuator cap and post-step Newton–Euler cap. Acceleration is estimated from the observed velocity change divided by elapsed simulation time.
- Robot–obstacle and eligible self collisions use the STL convex hulls. Supplemental cylinder collisions are disabled.
- Success: actual end-effector Marker within 2 cm, subject to the simulator / validator safety checks. End-effector speed is recorded; it is not a success criterion.
- Physical anchoring contacts / slip are outside this fixed-pivot reaching module.

## Reward

For joint position requests `u`, the training reward is

```math
r_t=24(d_t-d_{t+1})+8\mathbf{1}_{success}
-0.0005\|u_t-u_{t-1}\|^2
-8\Delta t\sum_{i,k}w(\delta_{ik})
\left(\frac{\max(0,-n_{ik}^{T}J_{p,ik}\dot q)}{0.15}\right)^2
-8\mathbf{1}_{self\ collision}-8\mathbf{1}_{other\ failure},
```

```math
w(\delta)=\operatorname{clip}\left(\frac{0.030-\delta}{0.030-0.005},0,1\right)^2,
\quad \Delta t=0.02\,s.
```

The closest-point sum includes STL–obstacle pairs with a positive gap below 3 cm; the code skips distances at or below `1e-9 m`. Velocities are evaluated before taking the action. The 5 mm value is the distance where the weight saturates, not a collision-distance guarantee. Command magnitude, ordinary clearance shaping, time cost and terminal-speed shaping are disabled.

Training executes the control interval and terminates on its first obstacle-contact step. The obstacle contact-duration cost is refunded and replaced by Approach Velocity. Self-collision and other safety failures retain their original penalties. Strict evaluation stops on prohibited contact at physics substeps and refunds the direct obstacle event cost. The archived no-contact reference trajectory is unchanged by this evaluation reward bookkeeping.

## Train and generate maps

```sh
python ppo_reaching/ppo12_stable/train.py --out results/ppo12/train --steps 262144 --seed 2026
python ppo_reaching/ppo12_stable/generate_maps.py --out results/ppo12/maps.json --count 12 --seed 20261201
python ppo_reaching/ppo12_stable/evaluate.py --maps results/ppo12/maps.json --out results/ppo12/maps_eval
```

Training starts from the included archived 4 N·m initialization, applies the PPO1.2 2 N·m environment, and fine-tunes for 262,144 transitions. It uses four environments, `n_steps=256`, batch 256, eight epochs, learning rate 0.0003, gamma 0.99 and GAE lambda 0.95. The supplied initialization and final model are checksum-verified. Training records episode rewards and components, periodic strict fixed-map evaluation, best / last / final checkpoints and a parameter-update check. New training results can vary across platforms and numerical libraries.

The map generator creates one reference plus `--count` cases in each of two perturbation tiers. It verifies start and goal geometry and requires a blocked sampled straight joint interpolation to the selected goal witness; it does not certify a feasible connecting trajectory.

## Verify

```sh
python ppo_reaching/ppo12_stable/tests/smoke.py
python ppo_reaching/ppo12_stable/train.py --out results/ppo12/train_smoke --steps 1024
```

The first check covers reward properties, the Gymnasium API, contact termination, STL-only collision geometry, torque checks and agreement with archived joint / velocity / Marker / time samples. `PROVENANCE.json` records model and asset checksums; `reference/` stores the original successful rollout.

This upload contains PPO1.2 stable, not the separate 300 / 400 / 600 / 1,200-map fine-tuned models or their evaluation datasets.

The [mixed-map training-size report](reports/training_size_mixed_20261201/README.md)
contains a separate evaluation snapshot for those task-specific models, with
overall and BINSAT-failure-subset success plots. The 400-map point is pending.
