# Portable package validation, 8 December 2026

Checks ran in a separate candidate directory on Biorobotics 2080, alongside
bounded production training/evaluation jobs. The native adapter reused the
existing pinned dependencies; no solver/controller/reward tuning was done.

| Check | Result |
| --- | --- |
| Native Wrap / Penetration / Anchor full trajectories | Identical to archived samples (maximum difference 0) |
| Four GPU map families, 8 worlds each | Finite 97D observations, valid reward decomposition, actual dynamics/RNE |
| Two independent PPO updates | 4,096 transitions per policy; both parameter vectors changed |
| GPU-trained ZIP versus PTH in native MuJoCo | Identical full native trajectory (maximum difference 0) |
| Checkpoint / asset / dataset integrity | 38 file hashes and fixed split/count checks passed |

Reference regression checks include failed episodes: reproducing a recorded
failure is a regression pass, not a successful reaching claim. GPU smoke
throughput excludes PPO updates; the training report includes updates. These
small concurrent smoke tests do not measure speedup or generalization.

Full native-versus-GPU contact equivalence remains incomplete, particularly
for long-wall near-contact rollouts; see the package README.
