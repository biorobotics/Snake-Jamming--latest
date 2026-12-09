# PPO1.2 GPU Batch migration

Portable snapshot of the MuJoCo Warp / mjlab backend used on the two RTX 2080s.
The original analytical anchoring module and simulation assets remain available.
This module trains **fixed-base 2D reaching**, without anchoring contact/slip
physics or an anchoring-safety reward.

## What is included

- Real batched MuJoCo dynamics, STL convex-hull geometry observations, contact
  termination, actual actuator torque and finite-difference-acceleration RNE.
- Independent PPO policies/optimizers and batched inference; four worlds per
  policy. The default two-shard study uses 36 worlds/GPU in phase 1 and 48/GPU
  in phase 2. Gradients are not shared between policies.
- Exact exported models for Wrap, Penetration, Anchor Reaching and mixed maps.
- Registered original PPO1.2 checkpoint in `../ppo_reaching/ppo12_stable/`.
- Compressed, fixed maps: training8000; mixed test2000/validation500;
  common test500/validation100 subsets; additional single-task300.
- Native MuJoCo evaluation, original full-trajectory reference fixtures, GPU
  smoke and actual PPO-update smoke commands.

## Backend boundary

GPU training uses MuJoCo **3.11.0**, MuJoCo Warp **3.11.0**, mjlab **1.6.1**,
Warp **1.20.0** and PyTorch **2.14.1+cu126** on Linux/Python 3.12.
Native evaluation uses MuJoCo **3.3.7** in a **separate environment**.

The GPU variant has `noslip_iterations=0` and MULTICCD disabled; native
evaluation retains the archived `noslip_iterations=5`. Margins are retained.
Long-wall near-contact closed-loop numerical equivalence is not established.
Operational GPU training and identical-input RNE checks do not establish full
native-contact equivalence. Use native evaluation for reported strict success.

Historical reports in `reports/historical_20261206/` are dated migration
snapshots, including unsuccessful parity attempts. They are not a declaration
that every migration check passed. New package validation is recorded in
`reports/portable_validation/` when available.

## GPU setup and checks

Run from the repository root. Use an NVIDIA Linux host and a dedicated venv:

```bash
python3.12 -m venv .venv-gpu
.venv-gpu/bin/python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
.venv-gpu/bin/python -m pip install -r ppo_batch/requirements-gpu.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
.venv-gpu/bin/python -m ppo_batch.verify_structure
.venv-gpu/bin/python -m ppo_batch.smoke --family mixed --device cuda:0
.venv-gpu/bin/python -m ppo_batch.train --smoke --device cuda:0
```

`smoke` times inference, real dynamics, geometry, reward and RNE after warm-up;
it excludes PPO updates. `train --smoke` performs 4,096 training transitions
per policy for two independent policies and verifies parameter updates.
Neither smoke is a generalization success-rate estimate.

## Full training

Default `config.json`: nested pool fractions 25/50/75%, then 30/40/60/80%;
six seeds 2026–2031; 2,097,152 additional transitions per policy; original
PPO1.2 weights with a fresh Adam optimizer. This is fine-tuning.

```bash
export SNAKE_BATCH_OUT="$PWD/results/batch"
# Phase 1, concurrently in separate shells:
.venv-gpu/bin/python -m ppo_batch.train --phase 1 --shard 0 --device cuda:0
.venv-gpu/bin/python -m ppo_batch.train --phase 1 --shard 1 --device cuda:1
# After both complete, run phase 2 with the same two commands and --phase 2.
```

`SNAKE_BATCH_CONFIG`, `SNAKE_BATCH_DATA` and `SNAKE_BATCH_CHECKPOINT` optionally
override the config, compressed map folder and initial checkpoint. Output is
repository-relative by default; no laboratory paths are required.
Every 32,768 transitions the group saves policy/Adam, action/minibatch RNG and
map-visit counts, then atomically commits its group manifest. Resume restores
those saved states but resets physical environments; it is not bitwise
equivalent to an uninterrupted rollout. Partial episode rows after the saved
step are rolled back. Keep an external copy of results before manual changes.

## Native evaluation and regression

Use Python 3.10 in another venv; do not replace GPU MuJoCo with the native pin:

```bash
python3.10 -m venv .venv-native
.venv-native/bin/python -m pip install -r ppo_batch/requirements-native.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl
.venv-native/bin/python -m ppo_batch.verify_native
.venv-native/bin/python -m ppo_batch.evaluate --limit 3
.venv-native/bin/python -m ppo_batch.evaluate \
  --checkpoint results/batch/arms/n2000_seed2026/policy_state.pth \
  --maps ppo_batch/data/test500.json.gz --output results/native/n2000_seed2026
```

Use `validation100.json.gz` for the fixed validation subset, and
`single_task300.json.gz` for the additional diagnostic set. Every checkpoint
uses identical map IDs; full 2,000-map results must be restricted to the same
500 IDs before comparisons. Partial evaluations do not have a final success
rate. Model selection remains independent of test outcomes.

The single-task set has Wrap/Penetration/Anchor Reaching **100 each**,
with **I=34, II=33, III=33** per task. Tiers are outcome-independent relative
geometry ranks, documented in `data/single_task_manifest.json`; they are not
calibrated difficulty labels. Existing mixed maps are not reclassified.
All maps have FK endpoint audits; continuous collision-free connectivity is
not certified merely by those endpoints.

## Fixed robot, control and reward

12 modules, six planar joints, gravity zero, fixed base,
`(L,T)=(-world Z,+world X)`, 97 observations and six normalized **absolute
position** actions, physical joint limits and original 0.05 rad servo cap.
Physics/control periods are 0.002/0.02 s; episode cap is 30 s.
Both actual actuator and RNE torque checks use 2 N m; RNE acceleration is
`(dq_after-dq_before)/actual_elapsed_simulation_time`.

The unchanged PPO1.2 reward is

```math
r_t=24(d_t-d_{t+1})+8\mathbf1_{success}
-0.0005\|u_t-u_{t-1}\|^2-r_{approach}
-8\mathbf1_{self\ collision}-8\mathbf1_{other\ failure},
```

with positive-gap closest-point Approach Velocity cost
`0.16 * sum(clip((0.03-gap)/0.025,0,1)^2 * (max(0,-v_point dot n)/0.15)^2)`.
Ordinary obstacle contact terminates training and its direct contact cost is
replaced by Approach Velocity. Command magnitude, ordinary clearance and
terminal-speed shaping are disabled. Success requires 2 cm reaching plus
collision/limits/torque and applicable ordered gate/front-entry conditions.
End-effector speed is recorded, not used for success.

## Resources and provenance

Do not launch many fork evaluators holding repeated full map dictionaries.
The packaged maps remove only stored drawing vertices. Use bounded workers,
spawn, periodic process recycling and job-level memory caps; the lab recovery
uses a 12 GiB training-group cap and 8 GiB evaluation-group cap on a 32 GiB host.
Raw transitions/s depend on workload and concurrency; archived aggregate GPU
throughput versus one four-environment CPU job is not per-policy acceleration.
`PROVENANCE.json` records the source code and checkpoint hashes.
