# PolarNWM (formerly ParallaxWM; code name TR-NWM): project state and handover

Status as of 2026-12-26. **Read `STATUS.md` first**: method, results, reproduction commands, next experiments. This file adds where things
are and how the user wants to work. For a new server, follow `SETUP.md`.

## 1. The method (main method = v30 recipe, retrained as v31)

- **Front end (frozen):** DINOv2-S features, PCA to 128 dimensions, 12x16 grid; MoGe-2 ViT-S metric depth, 48x64.
- **World model W3:** exact SE(2) transport by depth, plus a learned soft residual. 14.5M parameters, 45k steps, pose-ranking loss (0.2, tau 0.05).
- **Direction:** average of the prior's 64 paths, weight = prior x exp(80 x W3 score).
- **Distance:** the average path rescaled to the posterior median speed from four cues (current speed, W3 score, plan length, goal network). Weights per dataset in `rae_root/runs/v31/weights.json`; default `(.5, 0, 1, 1)`.
- `trnwm/final_v30.py` is frozen: do not edit it. S-32 (best-scoring of 32 paths) is only an ablation now.

## 2. Evaluation protocol

- **Split:** RAE-NWM's training and test recordings (user decision, 2026-12-25); MatNWM uses them too. 10% of training is the development split.
- **Items:** 500 random windows per dataset, frozen in `rae_root/runs/v31/items_test/`. **The test was run once.** Do not tune anything on it.
- **Units:** RECON 0.25, SACSoN 0.255, SCAND 0.36, GO Stanford 0.12 m. Our own code uses 0.38 m for SCAND internally (`METRIC_WAYPOINT_SPACING`); RAE-NWM's actions use 0.36. Mixing them caused a bug once.
- **"Development models"** (`runs/`) were trained on NWM's splits plus TartanDrive and may have seen some of the current test recordings. They are still behind the design ablations, Fig. 1, GO Stanford and Clean150.

## 3. Results

See `STATUS.md` §2. Sources: `rae_root/runs/v31/{results,ablation,paper}.json`, `rae_root/runs/v31/swap/results_onejump.json`, `runs/hab_clean150/results.json`.

## 4. What remains

See `STATUS.md` §4: Habitat training and closed loop first. Rules:
- **Pre-register** every run before it starts (hypothesis, decision rule, items) in `proposal/`.
- **Report the outcome whatever it is.**
- **Never** train on Clean150 scenes or tasks. Never change the agent after seeing Clean150 results.
- The paper is not yet updated with the same-item RAE-NWM comparison. If it is added, state that only the one-jump setting was run.

## 5. Where everything is (all Hugging Face repos are PRIVATE)

The dataset repo's upload from the old server did not finish: the raw RECON archive is missing there. The current SACSoN additions and the `rae_root/cache` features are only on the current machine; `scripts/rae_split_v31.sh` rebuilds the cache.

| What | Where |
|---|---|
| Code (this repo) | github.com/hkhoa239/nwm |
| **Current models, item lists, plans, results** (`rae_root/runs/`) | HF model repo `hk239/nwm`, folder `rae_root/` |
| Development history (`runs/`), paper drafts (`project/docs/{arxiv,iccv}`), pre-registrations (`project/proposal/`) | HF model repo `hk239/nwm` |
| Feature/depth cache (`cache/`: feats.npy, depth.npy, index, calib; includes `habitat/`) | HF dataset repo `hk239/nwm`, folder `cache/` |
| Raw robot data (NWM format: recon, scand, sacson, tartan, go_stanford, and our MP3D renders `habitat`) | HF dataset repo, `robot_nwm/<ds>.tar.part-*` (reassemble with `cat <ds>.tar.part-* \| tar x`) |
| Same robot data, public source (faster than our upload; ours was extracted from it) | HF `LittleB0sS/NavAnywhere`, `LAM-Data-*` archives |
| NWM split files, Clean150 tasks, RAE-NWM harness code | HF dataset repo, `external/{nwm/data_splits,injepa_clean150,raenwm}` |
| Frozen encoders | upstream HF: `facebook/dinov2-small` → `data/checkpoints/dinov2-small`; `Ruicheng/moge-2-vits-normal` → `data/checkpoints/moge-2-vits-normal` |
| MP3D scenes (Habitat) | **not uploaded** (licence). Get them with your own Matterport3D access; point `TRNWM_VLN` at the dir containing `data/scene_datasets/mp3d` |

On the current machine `TRNWM_ROOT` is the repo folder itself. On another machine, recreate this layout under one root (default `/mnt/data1/latent_nav`):

```
$TRNWM_ROOT/
  trnwm/            # this repo
  runs/  cache/     # from HF (model repo / dataset repo)
  rae_root/         # from HF (model repo); its own TRNWM_ROOT for the current results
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
- **Baselines.** Cite published baseline numbers; don't re-run baselines unless the user asks (RAE-NWM was, 2026-12-26).
  - The arXiv Table 1 copies MatNWM's Table 2 (cited) in MatNWM units.
  - Published rows from other papers are listed as references on other test items.
- **Paper style.** Write papers like papers: no file names, TODO IDs or process narration in the PDF. Pending results appear as red `\pending` values in neutral sentences.
- **Ask first.** Ask before starting new, unrequested work. Be critical.
- **Storage.** On the old server, never run `find` over `/mnt/data1`: it is a shared SMR disk.
