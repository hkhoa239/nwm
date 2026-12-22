# ParallaxWM (code name TR-NWM): project state and handover

Status as of 2026-12-23. Development so far was on the old server (`/mnt/data1/latent_nav`, user `minh`). That server
lost GPU access on 2026-12-22 (an admin ACL on `/dev/nvidia*`; do not work around it). The remaining benchmarks are
therefore moving to a new server. This file says what exists, where it lives, and what is left to run.

**New server: follow `SETUP.md` (environment, downloads, smoke tests) first.**

## 1. The method (main method = **S-32 with world model W3**)

- **Frozen front end:**
  - DINOv2-S features, PCA to 128 dimensions, on a 12×16 grid;
  - MoGe-2 ViT-S metric depth, on a 48×64 grid.
- **World model:**
  - exact SE(2) transport of the current features by depth and the planar motion (soft z-buffer; sky placed at 500 m);
  - plus a learned soft residual: `F̂ = M⊙F̃ + (1−M)⊙Φ_t + Δθ`.
  - W3 is 14.5M parameters (8 layers, width 384, 45k steps), trained with a pose-ranking loss (λ = 0.2, τ = 0.05).
  - Checkpoint: `runs/v17/W3/residual.pt`.
- **Path prior:** a mixture over 64 metric anchor paths, 1.9M parameters, `runs/v3/prior_speed/prior.pt`. The tuned config is in `runs/v3/tune_speedprior.json`.
- **S-K planner** (`trnwm/simple_planner.py`; `run_cfg(..., "simple:32")` in `trnwm/eval_items.py`):
  - take the top-K prior means;
  - render each with the world model;
  - score them by coverage-weighted cosine to the goal, with ω = M + 0.3(1−M);
  - take the argmax. K = 32.
- **Parameter count:** 16.4M trainable (world model + prior), plus 57.2M frozen (DINOv2-S, MoGe-2, PCA).

## 2. Evaluation protocol (user decision: MatNWM's protocol is primary)

- **Items:** 500 per dataset, drawn at random (seed 0) from NWM's test trajectories. Each item has 4 context frames and a goal 8 steps ahead.
- **Evaluation seeds:** 3 for stochastic planners; S-K is deterministic.
- **Our item lists:** frozen in `runs/v4/items_matnwm500/*.json` (with SHA-256), with item caches in `runs/v4/itemcache_matnwm500/`. MatNWM's own lists are unreleased.
- **Units:** the paper reports ATE in **MatNWM units** (step = RECON 0.25, SACSoN 0.255, SCAND 0.36, TartanDrive 0.72, GO Stanford 0.12 m).
  - Result JSONs store `ate` in NWM legacy units (SCAND 0.38 m).
  - `trnwm/paper_arxiv.py` converts them with `LEG`.
- **NWM's predefined 100-item sets** are speed-biased (SCAND items 0.18 vs 0.36 m/step). They were used during development, so treat them as a dev set and never as a test.

## 3. Results that exist (all one training seed)

| Result | Source |
|---|---|
| Lattice planner + W3 on the 500-item test draw: 1.04 / 1.38 / 0.72 (RECON / SACSoN / SCAND, MatNWM units), TartanDrive 1.70 | `runs/v18/swap.json` |
| Straight line, training speed, same items: 1.69 / 2.12 / 0.88, TartanDrive 2.83 | `runs/v4/eval_matnwm.json` |
| World-model design ablation (dev) | `runs/v16/eval/`, `runs/v17/` |
| K selection, direction vs distance (dev, replicated) | `runs/v19`–`runs/v23` |
| Habitat Clean150 zero-shot, S-32: SR 43.33%; path prior alone 46.67% | `runs/hab_clean150/results.json` |

## 4. What remains to run (each fills red `\pending` cells in the arXiv paper)

Rules:
- **Pre-register** every run before it starts (hypothesis, decision rule, items) in `project/proposal/`.
- **Report the outcome whatever it is.**
- **Never** train on Clean150 scenes or tasks. Never change the agent after seeing Clean150 results.

| ID | Experiment | Output read by `python -m trnwm.paper_arxiv` |
|---|---|---|
| E1 | S-32, the prior's top path, random of the 32 proposals (3 eval seeds), and oracle of the 32, on the 500-item test draw (recon, scand, sacson, tartan, go_stanford). Needs a new entry point (see below). | `runs/iccv_test/test.json` = `{ds: {"S-32"\|"PRIOR"\|"RAND-32"\|"ORACLE-32": {"ate": legacy, "ate_m": metres}}}` |
| E3 | Training seeds 1 and 2 of W3 (same recipe as `scripts/v17_wmpred.sh`, W3 line) and of the prior, then S-32 on the test draw. **Train the prior with `--speed-key vo_speed_v3`**; the default key caused invalid seeds before. | `runs/arxiv_seeds/seeds.json` = `{ds: {"S-32": [ate_s0, ate_s1, ate_s2]}}` |
| E4 | Latency of one S-32 step (front end + 32 renders + score), median over items. Record the GPU model. | `runs/arxiv_latency/latency.json` = `{"S-32": {"median_ms", "gpu"}}` |
| E5 | Habitat-trained world model W6 on Clean150 (S-32, seeds 0–2). W6 = W3 recipe on robot data + MP3D train/dev renders (`scripts/hab_train_b.sh`). The saved W6 checkpoint is only at step 25,000 of 45,000 and has no optimizer state, so **retrain W6 from scratch** (~3.5 h at 3.8 it/s). | `runs/hab_clean150_w6/results.json` = `{"S-32": {"sr_per_seed", "spl_per_seed"}}` |
| (optional) | S-32 and the prior on NWM's 100 items, for an appendix only, labelled as a dev set | not read by the paper |

**E1 entry point.** `eval_simple.test()` refuses to run, because v19's dev decision was "not accepted". S-32 was adopted later, after the v20/v22 replications. Write a new function that:
- loads the models like `eval_simple.models()` and each item cache `runs/v4/itemcache_matnwm500/<ds>.npz`;
- runs `run_cfg(..., "simple:32")` and `"prior_top"`;
- adds RAND-32 and ORACLE-32 from `simple_planner._ranked_paths(prior, ctx, 32)`: a uniform pick (seeds 0–2), and the path with the lowest ATE to the recorded path;
- writes legacy ATE (`metrics(...)[:, 0]`) and metric ATE (`[:, 2]`).

**After the runs:**
1. Run `python -m trnwm.paper_arxiv` (CPU-only: `CUDA_VISIBLE_DEVICES=`).
2. Run `cd project/docs/arxiv && ./build.sh`.
3. Re-read the sentences that carry the new numbers. Add only the comparisons the outcome supports.

## 5. Where everything is (all Hugging Face repos are PRIVATE)

The upload from the old server (started 2026-12-23 00:38; ~15 MB/s with HF_XET_HIGH_PERFORMANCE=1) went in this order: runs → drafts → external →
cache → `habitat` renders → public robot datasets. Check the repo before relying on a folder; the old server's log is
`/mnt/data1/latent_nav/_hf_stage/push.log`, and re-running `HF_XET_HIGH_PERFORMANCE=1 _hf_stage/push2.sh` resumes.

| What | Where |
|---|---|
| Code (this repo) | github.com/hkhoa239/nwm |
| Run outputs + our checkpoints (`runs/`), paper drafts (`project/docs/{arxiv,iccv}`), pre-registrations (`project/proposal/`) | HF model repo `hk239/nwm` |
| Feature/depth cache (`cache/`: feats.npy, depth.npy, index, calib; includes `habitat/`) | HF dataset repo `hk239/nwm`, folder `cache/` |
| Raw robot data (NWM format: recon, scand, sacson, tartan, go_stanford, and our MP3D renders `habitat`) | HF dataset repo, `robot_nwm/<ds>.tar.part-*` (reassemble with `cat <ds>.tar.part-* \| tar x`) |
| Same robot data, public source (faster than our upload; ours was extracted from it) | HF `LittleB0sS/NavAnywhere`, `LAM-Data-*` archives |
| NWM split files, Clean150 tasks, RAE-NWM harness code | HF dataset repo, `external/{nwm/data_splits,injepa_clean150,raenwm}` |
| Frozen encoders | upstream HF: `facebook/dinov2-small` → `data/checkpoints/dinov2-small`; `Ruicheng/moge-2-vits-normal` → `data/checkpoints/moge-2-vits-normal` |
| MP3D scenes (Habitat) | **not uploaded** (licence). Get them with your own Matterport3D access; point `TRNWM_VLN` at the dir containing `data/scene_datasets/mp3d` |

Recreate the project layout under one root and set `TRNWM_ROOT` to it (default `/mnt/data1/latent_nav`):

```
$TRNWM_ROOT/
  trnwm/            # this repo
  runs/  cache/     # from HF (model repo / dataset repo)
  data/robot_nwm/<ds>/   data/checkpoints/{dinov2-small,moge-2-vits-normal}/
  external/{nwm/data_splits,injepa_clean150,raenwm}/
  docs/ proposal/   # from the HF model repo, folder project/
```

Code paths read `TRNWM_ROOT`, `TRNWM_VLN` (Habitat env and MP3D; default `/mnt/data1/vln`) and `TRNWM_CACHE`. The training scripts read with `TRNWM_MMAP=1`.

## 6. Environment

- **Main environment:** Python 3.10.12, torch 2.14.1+cu126. Full pin list in `requirements.txt`; MoGe comes from git at commit 74fbce0.
- **Habitat:** a separate env with habitat-sim 0.3.3 (`$TRNWM_VLN/envs/vln-sim/bin/python`). It runs `trnwm/hab/*.py` as plain scripts.
- **Tests:** `pytest tests/` (geometry, camera, calibration, harness).

## 7. Working rules from the user

- **No fabrication.**
  - Every number in a paper comes from a JSON through a generator (`paper_arxiv.py`).
  - Keep what is proven separate from what is conjecture.
- **Baselines.** Cite published baseline numbers; don't re-run baselines.
  - The arXiv Table 1 copies MatNWM's Table 2 (cited) in MatNWM units.
  - Published rows from other papers are listed as references on other test items.
- **Paper style.** Write papers like papers: no file names, TODO IDs or process narration in the PDF. Pending results appear as red `\pending` values in neutral sentences.
- **Ask first.** Ask before starting new, unrequested work. Be critical.
- **Storage.** On the old server, never run `find` over `/mnt/data1`: it is a shared SMR disk.
