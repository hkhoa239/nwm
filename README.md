# TR-NWM: Transport–Residual Navigation World Model (MVP implementation)

This implements the method in `../proposal/research_proposal.md` (§5). The principle: **learn only what geometry cannot predict.**

## What is implemented

| Proposal | Module | Notes |
|---|---|---|
| §5.1 frozen front-end | `trnwm/frontend.py` | DINOv2-S patch tokens (PCA to 128-d, 12×16 grid); MoGe-2 ViT-S metric depth (48×64), run with a fixed per-dataset field of view |
| Calibration | `trnwm/prepare.py` | Per-dataset intrinsics (median MoGe estimate); camera height and pitch from a RANSAC ground plane |
| §5.2 exact transport | `trnwm/geometry.py` | Lift → SE(2) transform → project → soft z-buffer splat. **No learned parameters, no action embedding.** Unit-tested: group-action composition (Prop. 2a), round trip, identity, rotation non-co-visibility (Lemma 5.1) |
| §5.3 residual | `trnwm/residual.py`, `train_residual.py` | Transformer (4.9 M parameters) that fills only non-co-visible cells: $\hat F = M\,F_\text{transport} + (1-M)\,P$ |
| §5.4 Expert 1 | `trnwm/expert1_pnp.py`, `goal_table.py` | SIFT matches + current-frame metric depth + PnP-RANSAC, refined to planar SE(2) |
| §5.4 calibration and posterior | `trnwm/goal_table.py` | Calibrated on training data: depth scale, error model (relative to distance, shrinking with inliers), speed prior $p_0$ |
| §5.4 Expert 2 | `trnwm/goal.py` | Rendered feature agreement of transport+residual at candidate endpoints (top-k only) |
| §5.6 path prior | `trnwm/prior.py`, `train_prior.py` | Anchor-mixture Gaussian over metric arc-length paths (1.7 M parameters), trained with hindsight goals and the same Expert 1 evidence used at test time |
| §5.5 planner | `trnwm/planner.py` | Two-arc lattice + prior proposals; goal term with shared goal samples; BEV collision grid with hard constraint; selection $\arg\max[\beta\log\pi_\phi - J/\tau]$ (Prop. 8) |
| Evaluation | `trnwm/eval_offline.py`, `metrics.py` | NWM's own predefined 100-item test sets; legacy ATE/RPE (verified identical to NWM's `evo` call) plus metric ATE, final error and heading |

Not implemented: Habitat closed loop (the scenes need your Matterport credentials), counterfactual camera augmentation in simulation, local multi-frame memory, and real-robot deployment.

## Design changes forced by the data (all documented in code)

1. **Expert 1 is keypoint PnP, not patch-feature matching.** Measured on SCAND training pairs:
   - Patch-level DINO matching with cross-frame depth differences left forward translation **uncorrelated** with the truth (r ≈ 0.0).
   - Per-frame monocular depth scale fluctuates by about 18% between views (median |log ratio|).

   PnP uses only the current frame's depth. This is an empirical instance of Prop. 4's forward-axis weakness.
2. **The metric-depth scale is calibrated per dataset from training odometry**, using only the well-tracked regime (≥40 inliers, distance < 4 m). On TartanDrive, long motions are not tracked, and the raw ratio would be meaningless.
3. **When Expert 1 fails, the goal term is masked** and the path prior plus collision decide (Prop. 8).

## Reproduce

```bash
source ~/venvs/trnwm/bin/activate      # torch 2.14.1+cu126, transformers 5.20, moge (see setup in the run log)
cd /mnt/data1/latent_nav/trnwm
python tests/test_core.py && python tests/test_calib.py
PY=python scripts/train_all.sh
```

Caches go to `/mnt/data1/latent_nav/cache/`; runs and logs go to `/mnt/data1/latent_nav/runs/`.

**Results of the first full run:** `/mnt/data1/latent_nav/runs/RESULTS.md`.

## Data caveats

- **SACSoN:** only 77 of NWM's 100 evaluation items can be used with this release; the others are missing or truncated trajectories. SACSoN numbers are therefore **not strictly comparable** with NWM's published SACSoN results.
- **Evaluation-set bias:** NWM's evaluation sets are the 100 items *least predictable by forward motion*. On SCAND their mean 8-step forward motion is 1.41 m, against 2.91 m in training. Any training-distribution speed prior is biased on them. NWM's hand-set per-dataset CEM prior mean alone scores ATE 1.03 on SCAND, better than NWM's 1B planner (1.28).
