# Results — which files are authoritative

The thesis reports numbers under the confidence-first selection policy.
Those live in `v2_1pt0/`.

## Authoritative

- `v2_1pt0/eval_mm_{NN,NC,CC,CN}_cf.json` — Tables 5.1 and 5.2
- `v2_1pt0/ablation_cf.json` — Tables 6.1 and A.1
- `v2_1pt0/seed_stats_mm.json` — three-seed statistics (42 / 43 / 44)
- `v2_1pt0/twostage_{cv,learned}_*.json` — deployable two-stage evaluation
- `v2_1pt0/frontier_sweep.json` — OBB radius sweep
- `eval_mm_nuscenes_latency.json` — 89.3 ms per sample on a GTX 1080 Ti
- `final_nuscenes_comparison.json` — baselines only. Its
  `SafeDAG-LSTM (ours)` row is a superseded 822 K single-modal model and is
  not part of the thesis.

## Superseded, kept for provenance

- `eval_mm_{NN,NC,CC,CN}.json` — the same runs under the earlier
  min-separation-first selector. Collision and feasibility figures are
  identical, since they do not depend on the policy. The selected ADE is
  higher (5.44 m instead of 4.01 m on nuScenes clean) because that policy
  preferred the most evasive safe mode over the most confident one.
- `ablation/` — pipeline ablation under that same earlier policy
- `legacy/` — hard-safety v1 and SafeDAG-LSTM era files, fully superseded
