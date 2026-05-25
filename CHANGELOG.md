# Changelog

## v1.0-thesis-final (Phase 12 — final submission)

- New: SafeDAG-MM (multi-modal, K=6) with GMM-NLL + WTA + diversity losses.
- New: OBB hard safety projection (radius 4.0 m, Shapely + SAT fallback).
- New: Kinematic smoother (yaw / a_lon / a_lat / jerk clipping + re-integration).
- New: Feasibility filter — selects safest and feasible mode at inference.
- New: 4-way evaluation matrix (train × test cross-dataset).
- New: 600-DPI real-scene figure renderer.
- Result: collision ≤ 3.13 %, feasibility ≥ 95.14 % across all conditions.

## v0.9 (Phase 10 — single-modal SafeDAG-LSTM, baseline benchmark)

- 5-model benchmark on nuScenes + Challenger.
- v1 hard safety projection (point-distance, 2.5 m).
- Multi-seed ablation and Pareto analysis.

## Earlier phases

See archive/legacy_phases/ for Phase 6–9 code and `git log --all` for full
history.
