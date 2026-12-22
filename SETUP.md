# Setting up ParallaxWM on a new server

You need a GPU with a CUDA 12.x driver, about 120 GB of free disk, and a Hugging Face token with access to the private
repos `hk239/nwm` (run `hf auth login`). Habitat (experiment E5) additionally needs your own Matterport3D access.

## 1. Project root and code

```bash
export TRNWM_ROOT=/data/latent_nav            # any path; put this export in ~/.bashrc
export TRNWM_VLN=$TRNWM_ROOT/vln              # Habitat env + MP3D scenes live here
mkdir -p $TRNWM_ROOT && cd $TRNWM_ROOT
git clone git@github.com:hkhoa239/nwm.git trnwm
```

All code reads `TRNWM_ROOT` (default `/mnt/data1/latent_nav`). Run modules from the repo:
`cd $TRNWM_ROOT/trnwm && python -m trnwm.<module>`.

## 2. Main Python environment (Python 3.10, torch 2.14.1 + CUDA 12.6)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh          # if uv is missing
uv venv ~/venvs/trnwm --python 3.10
uv pip install --python ~/venvs/trnwm/bin/python -r $TRNWM_ROOT/trnwm/requirements.txt \
    --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match
~/venvs/trnwm/bin/python -c "import torch, moge; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If `flex-gemm` (an optional MoGe dependency, built from git) fails to build, remove its line from `requirements.txt`
and install again; our code does not use it.

## 3. Download checkpoints, runs and drafts (model repo, ~3 GB)

`HF_XET_HIGH_PERFORMANCE=1` matters: without it, transfers can be about 30× slower.

```bash
export HF_XET_HIGH_PERFORMANCE=1
HF=~/venvs/trnwm/bin/hf
cd $TRNWM_ROOT
$HF download hk239/nwm --include "runs/*" --include "project/*" --local-dir $TRNWM_ROOT
mv project/docs project/proposal project/survey.md . && rmdir project
```

Key files:
- `runs/v17/W3/residual.pt`: world model.
- `runs/v3/prior_speed/prior.pt`: path prior; its config is in `runs/v3/tune_speedprior.json`.
- `runs/v4/items_matnwm500/`, `runs/v4/itemcache_matnwm500/`: the 500-item test draw.
- `runs/hab_train/W6/`: partial Habitat model. It must be retrained; see CLAUDE.md, E5.

## 4. Download the data (dataset repo)

```bash
# feature/depth cache (~26 GB): enough for E1, E3, E4 and W6 training
$HF download hk239/nwm --repo-type dataset --include "cache/*" --include "external/*" --local-dir $TRNWM_ROOT

# frozen encoders (public)
$HF download facebook/dinov2-small        --local-dir data/checkpoints/dinov2-small
$HF download Ruicheng/moge-2-vits-normal  --local-dir data/checkpoints/moge-2-vits-normal
```

Raw robot trajectories (`data/robot_nwm/<ds>/<traj>/{*.jpg,traj_data.pkl}`) are needed only to rebuild the cache or
render figures. `habitat` holds our MP3D renders:

```bash
mkdir -p _dl data/robot_nwm
for ds in habitat recon scand sacson tartan go_stanford; do
  $HF download hk239/nwm --repo-type dataset --include "robot_nwm/$ds.*" --local-dir _dl
  (cd _dl/robot_nwm && sha256sum -c $ds.sha256) && cat _dl/robot_nwm/$ds.tar.part-* | tar -x -C data/robot_nwm \
    && rm -f _dl/robot_nwm/$ds.tar.part-*
done
```

The public datasets (everything except `habitat`) are also on HF `LittleB0sS/NavAnywhere` (`LAM-Data-*` archives),
which is where ours came from.

## 5. Habitat environment (only for E5, closed loop on Clean150)

```bash
# conda/mamba; habitat-sim 0.3.3 is published for Python 3.9 only
mamba create -y -p $TRNWM_VLN/envs/vln-sim -c conda-forge -c aihabitat python=3.9 habitat-sim=0.3.3 headless
$TRNWM_VLN/envs/vln-sim/bin/python -m pip install numpy pillow
```

Matterport3D scenes are not redistributable. Download them with your own MP3D access, using the official
`download_mp.py --task habitat`, so that `$TRNWM_VLN/data/scene_datasets/mp3d/<scene>/<scene>.glb` exists (90 scenes).
Check: `cd trnwm/trnwm/hab && $TRNWM_VLN/envs/vln-sim/bin/python -u sim_check.py`.

## 6. Smoke tests

```bash
cd $TRNWM_ROOT/trnwm
~/venvs/trnwm/bin/python -m pytest -q tests/
CUDA_VISIBLE_DEVICES= ~/venvs/trnwm/bin/python -m trnwm.paper_arxiv     # regenerates paper tables from runs/ (CPU)
cd $TRNWM_ROOT/docs/arxiv && ./build.sh                                  # LaTeX build (needs latexmk)
```

The arXiv `build.sh` also re-exports a draw.io figure. If that step fails without network or Chrome, the committed
`figures/*.pdf` are already there; run only `latexmk -pdf main.tex`.

## 7. Running

- Training reads the cache with `TRNWM_MMAP=1`.
- Scripts in `scripts/` show the exact recipes; W3 is the `W3` line of `scripts/v17_wmpred.sh`.
- Then follow CLAUDE.md §4 (E1, E3, E4, E5). Pre-register each run first.
