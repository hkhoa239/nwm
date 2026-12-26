# PolarNWM: planning which way and how far with a geometric world model

Code for PolarNWM (earlier names in the code: TR-NWM, ParallaxWM), a visual navigation planner that learns only what geometry cannot predict.

- **World model:** current image features are moved to a candidate pose exactly, with metric depth and the planar motion; a small transformer predicts the correction.
- **Planner:** a path prior proposes 64 paths. The world model decides *which way* (a weighted average of the paths), and a separate speed estimate decides *how far*.

| Start here | |
|---|---|
| [`STATUS.md`](STATUS.md) | current results, how to reproduce them, next experiments |
| [`SETUP.md`](SETUP.md) | environment and downloads |
| [`CLAUDE.md`](CLAUDE.md) | project handover and working rules |

## Code map

| Part | Module |
|---|---|
| Frozen features and depth, calibration, caches | `trnwm/frontend.py`, `prepare.py`, `camera.py` |
| Exact transport | `trnwm/geometry.py` |
| World model and its training | `trnwm/residual.py`, `train_residual.py` |
| World-model score | `trnwm/goal.py` (`expert2_scores`) |
| Path prior | `trnwm/prior.py`, `train_prior.py` |
| Speed networks | `trnwm/speednet.py`, `speednet2.py`, `goalspeed.py` |
| Planner: direction and distance | `trnwm/final_v30.py`, `fuse.py` |
| Training and test on RAE-NWM's split | `trnwm/rae_split.py`, `scripts/rae_split_v31.sh` |
| Ablations | `trnwm/ablate_v31.py` |
| RAE-NWM on the same items | `trnwm/raenwm_swap.py`, `scripts/raenwm_swap.sh` |
| Habitat | `trnwm/hab/`, `hab_agent.py`, `hab_clean150.py` |

Other modules and `scripts/v*.sh` are the development history. Model weights and data are in private Hugging Face repos.
