# Training-size comparison on the same mixed maps

This snapshot compares the existing 2D BINSAT adapter against **task-specific PPO1.2 fine-tuned models** on the same 300 test maps. These models are separate from the original single-obstacle PPO1.2 stable checkpoint bundled two directories above. This report does not claim that the bundled checkpoint attains the rates below.

## Overall execution success

![Overall success](baseline_vs_300_400_600_1200.png)

| Method / training maps | Mean successful execution |
|---|---:|
| BINSAT baseline | 19.33% |
| PPO1.2, 300 / 1,200 | 19.67% |
| PPO1.2, 400 / 1,200 | Pending |
| PPO1.2, 600 / 1,200 | 21.33% |
| PPO1.2, 1,200 / 1,200 | 10.17% |

PPO rates are the arithmetic mean of two independently trained models at each training size. Each model is evaluated on all 300 identical maps; there is no per-map model selection. BINSAT completed 58 of the 300 maps within its fixed multi-attempt search and tracking budget. Missing 400-map results are not estimated or interpolated.

## Conditional success on BINSAT failures

![Success on BINSAT-failed maps](binsat_failed_vs_training_size.png)

The subset is fixed to the same 242 maps on which BINSAT did not execute successfully within the tested budget. The mean PPO success rates are 17.15% (300 training maps), 17.36% (600) and 6.82% (1,200). Each completed point averages two model evaluations on all 242 maps. "BINSAT failed" is a budgeted experimental outcome, not proof that the task has no solution.

## Settings and scope

- Fixed 1,200-map anchor-reaching training pool; subsets are nested prefixes. Requested sizes are 300, 400, 600 and 1,200.
- Same per-replica 120-map warm-up initialization; 8,388,608 additional transitions, fresh Adam, the original reward / controller and the same 60-map validation set. Test outcomes do not select weights.
- The 300-map set contains 120 two-element and 180 three-element maps. Three-element maps are local perturbations of three historical PPO-success cases. This is a local transfer evaluation, not an unconditional random-map benchmark.
- Fixed pivot, six planar active joints, 2 N·m actuator and Newton–Euler limits, STL-hull collision checking, joint limits, a 30 s simulation horizon and a 2 cm goal tolerance. Gate / cavity tasks require ordered entry. No terminal-speed success condition or physical anchoring / slip model.
- BINSAT uses the existing 2D latent / Bezier adapter, without FDDP. Search attempts have time caps of 12, 18, 24, 60 and 120 s, expansion caps of 450 / 450 / 450 / 1,500 / 2,500 and up to three tracking speeds. Successful execution stops the attempts. This is not a matched planning-compute-budget comparison.

`SUMMARY.json` and `BINSAT_FAILED_TRAINING_SIZE.json` contain exact numerators, denominators and per-model counts. `EXPERIMENT_PROVENANCE.json` records dataset and checkpoint fingerprints. The images omit explanatory footnotes; the methodology is retained here. Complete fine-tuned weights and the full map dataset are not part of this snapshot.
