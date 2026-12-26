# PolarNWM: status (2026-12-26)

Current results, how to reproduce them, and the next experiments. Setup is in `SETUP.md`.
Lower is better for every ATE below. ATE is in dataset steps (RECON 0.25 m, SACSoN 0.255 m, SCAND 0.36 m) over a 2 s plan.

## 1. Method

1. **Path prior:** 64 candidate paths with probabilities, from the current and goal images.
2. **World model (W3):** moves the current features to each path's end pose with exact geometry (depth + SE(2)) and corrects them with a learned residual. Each predicted view is scored against the goal.
3. **Direction:** weighted average of the 64 paths, weight = prior probability x exp(80 x score).
4. **Distance:** the average path is rescaled to a speed inferred from the current speed, a goal network, the path's own length and the world-model score.

Size: 25.5M trained parameters, 82.7M with the frozen DINOv2-S and MoGe-2 encoders. Code: `trnwm/final_v30.py`, `trnwm/rae_split.py`.

## 2. Results

**Main test.** Trained on RAE-NWM's training recordings, tested once on 500 random windows per dataset from its test recordings. Mean of three path-prior seeds.

| Method | RECON | SACSoN | SCAND | mean |
|---|---|---|---|---|
| **PolarNWM** | **0.855** | **1.048** | **0.502** | **0.801** |
| 95% interval | 0.81-0.90 | 0.92-1.19 | 0.42-0.60 | |
| One configuration for all datasets | 0.873 | 1.161 | 0.445 | 0.826 |
| Without the world model | 1.130 | 1.204 | 0.478 | 0.937 |
| Best-scoring of 32 paths | 0.979 | 1.199 | 0.731 | 0.970 |
| Straight line | 1.691 | 2.204 | 0.784 | 1.560 |

**RAE-NWM on the same items** (first 100 of the 500 per dataset, its released checkpoint and planner, one direct 8-step prediction, 4 Euler steps).

| Method | RECON | SACSoN | SCAND | mean |
|---|---|---|---|---|
| **PolarNWM** | **0.866** | **1.025** | **0.537** | **0.809** |
| RAE-NWM | 1.293 | 2.810 | 1.033 | 1.712 |
| Mean of RAE-NWM's candidates, no model | 1.699 | 3.821 | 0.830 | 2.117 |
| Straight line | 1.659 | 2.117 | 0.797 | 1.524 |

PolarNWM - RAE-NWM: -0.90, 95% interval [-1.05, -0.76].

**What this does and does not show**
- PolarNWM is better than RAE-NWM *in this setting* on these items. RAE-NWM's released rollout (eight 1-step predictions) was **not** run on them: the run was stopped early.
- It compares whole systems. The planner/world-model swap was not finished, so the gap cannot be credited to the world model. On SACSoN much of it is probably the slow speed RAE-NWM's planner samples at.
- The world model's gain is on turns (-29% error beyond 20 degrees). On SCAND it gives no clear gain.
- The world-model score does not help as a distance cue: removing it gives 0.792. The configuration chosen on development data stays the main result.
- Without calibration the method fails on a robot absent from training (GO Stanford).
- The world model was trained with one seed.

**Closed loop (Habitat, Clean150), older agent.** Earlier models without simulator training, executing the best of 32 paths: success 43.3%; the path prior alone 46.7%. **The current planner has not been run in closed loop.**

## 3. Reproduce

Everything below runs from the repo root with `TRNWM_ROOT=$PWD` (data inside the repo folder, all git-ignored).

```bash
hf download hk239/nwm --include "rae_root/*" --local-dir .      # private repo: models, item lists, stored plans
export PYTHONPATH=$PWD; PY=~/venvs/trnwm/bin/python
```

| What | Command | Needs |
|---|---|---|
| Unit tests | `TRNWM_ROOT=$PWD $PY -m pytest -q tests` | CPU, seconds |
| Main table from the stored plans | `TRNWM_TRAIN_DS="recon scand sacson" TRNWM_ROOT=$PWD/rae_root $PY -m trnwm.rae_split report` | CPU, under a minute. Checked 2026-12-26: `results.json` is identical |
| RAE-NWM table from the stored plans | `TRNWM_ROOT=$PWD/rae_root $PY -m trnwm.raenwm_swap onejump` | CPU, under a minute |
| Full pipeline: train, choose cue weights on development data, test | `$PY -m trnwm.rae_split setup` (with `TRNWM_ROOT=$PWD`), then `scripts/rae_split_v31.sh` | raw robot data, RAE-NWM's split lists, about 60 GB of disk; about 19 h on an RTX 3060, of which the world model takes about 11 h |
| RAE-NWM run | `scripts/raenwm_swap.sh` | RAE-NWM's code and checkpoint, second environment with its packages, 6 GB of GPU memory. Resumes the unfinished parts |

- The pipeline skips finished stages (`rae_root/runs/v31/stage/`). To retrain, start from a `rae_root/` without `runs/`.
- SACSoN: 116 of the listed recordings are missing from the usual release. `scripts/sacson_missing.py` and `scripts/sacson_cut.py` rebuild them from the public recordings. SCAND: 399 of 444 training and 100 of 112 test recordings are available.

**Models** (in the Hugging Face repo)

| File under `rae_root/runs/` | What |
|---|---|
| `v17/W3/residual.pt` | world model |
| `v24/prior_new_s{0,1,2}/prior.pt` | path prior, three seeds |
| `v26/all_f-1.pt` | current-speed network used at test time |
| `v24/speednet/speednet_f-1.pt` | speed network that feeds the path prior |
| `v30/goal_f-1.pt` | goal network |
| `v31/weights.json`, `v27/len_train.npz`, `v30/lik_f0.npz` | cue weights and error models of the distance step |

## 4. Next experiments

Write the hypothesis, the items and the decision rule down before each run, and report the outcome either way.

### 4.1 Train on Habitat data, then closed loop (main next step)

**Question.** Does the current planner work in closed loop, and does the world model help there? So far the prior alone was as good.

**Before starting**
- The Habitat environment works, but the **Matterport3D scenes are missing on the current machine**. They need the owner's own licensed access. Training (step 1) does not need them, because the rendered frames are already cached in `cache/habitat`.
- Never train on Clean150 scenes or tasks.

| Step | What | Cost |
|---|---|---|
| 1 | World model W6 = W3 recipe on robot data + our MP3D renders: `scripts/hab_w6.sh` | about 11-14 h (estimate, RTX 3060) |
| 2 | Retrain the path prior with the Habitat data. Open design point: turning on the spot, which robot data never shows | about 1-2 h (estimate) plus design |
| 3 | Put the current planner into the agent (`trnwm/hab_agent.py`): average of 64 paths instead of best of 32. Speed is known in the simulator, so the distance step reduces to the known step length | code |
| 4 | Harness check: the old agent must reproduce 61.1% (+-3 points) on the 72 development tasks | needs scenes |
| 5 | Compare on the 72 development tasks: prior alone, W3, W6, each with averaging and with picking. Choose one agent and freeze it | needs scenes |
| 6 | Clean150 once, three seeds, frozen agent | needs scenes |

**Decision rule.** The world model helps in closed loop only if the paired success difference to the prior alone has a 95% interval (resampling buildings) above 0.
**Must be disclosed.** Clean150 results of an older agent were already known, so all choices have to come from the development tasks. Averaging can blend two ways around an obstacle; count collisions and stuck episodes.
**Published references on Clean150** (InJePA's table): NoMaD 28.2%, RAE-NWM 13.3%, InJePA 65.3%, LWM-CroCo 70.2%.

### 4.2 Smaller experiments

| Experiment | Why | Cost (RTX 3060) |
|---|---|---|
| Runtime per decision | only parameter counts are reported | minutes |
| Finish the planner/world-model swap | separates world model from planner | about 20 min |
| RAE-NWM's released rollout on the same items | completes the planned comparison | about 3 h |
| World model without geometric transport | tests the main design claim directly | about 11 h |
| Two more world-model seeds | true training variance | about 22 h |
