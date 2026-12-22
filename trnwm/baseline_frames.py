"""Qualitative only: the released RAE-NWM-B's predicted frame 8 steps ahead under the GROUND-TRUTH motion, for the test items
of the image-space figure (docs/ijcai/figures/assets_qualitative/provenance.json). No metric is computed or reported.

RAE-NWM-B is not a row of Table 1 (MatNWM, the only world model there, has no released weights); it is the released model
whose planner is MatNWM's harness. It was trained on RECON, SACSoN and SCAND only, so TartanDrive is not rendered.
Everything model-side is RAE-NWM's own code, unchanged:
  * evaluator, checkpoint, transforms (4:3 centre crop -> 224 x 224) and item loading: as trnwm.raenwm_runner;
  * ground-truth conditioning: exactly EvalDataset.__getitem__ (external/raenwm/datasets.py): _compute_actions ->
    normalize_data(ACTION_STATS) -> get_delta_np;
  * generation: WM_Planning_Evaluator.autoregressive_rollout_latent (rollout_stride 1, i.e. 8 autoregressive steps, 50 Euler
    steps as released) and decode_latent_to_img; one sample, seed 0.

PYTHONPATH=envs/raenwm_pkgs:trnwm python -m trnwm.baseline_frames {recon|scand|sacson}   ->   docs/ijcai/figures/assets_image_pred/raenwm/
"""
import json
import os
import pickle
import random
import shutil
import sys
from argparse import Namespace

import numpy as np

from .raenwm_runner import CKPT, RAE, WORK

ROOT = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "")
SRC = f"{ROOT}/docs/ijcai/figures/assets_qualitative/provenance.json"
OUT = f"{ROOT}/docs/ijcai/figures/assets_image_pred/raenwm"
DSS = ("recon", "scand", "sacson")          # RAE-NWM-B's training datasets


def run(ds, name, t, seed=0, grid_file=None, grid_out=None):
    """Default: the frame 8 steps ahead under the ground-truth motion. With grid_file: RAE-NWM-B's planner score (DINO-latent
    distance of the imagined final frame to the goal, its dino_latent_loss) for straight-line candidates ending at each grid
    point, built as its 'line' sampler builds them (constant normalized per-step delta, heading from calculate_delta_yaw);
    one sample per candidate, as its planner does. Qualitative only."""
    run_dir = os.path.join(WORK, f"fig_{ds}")
    os.makedirs(run_dir, exist_ok=True)
    for n in ("RAE", "data", "models"):
        dst = os.path.join(run_dir, n)
        if not os.path.exists(dst):
            os.symlink(os.path.join(WORK, n), dst)
    if os.path.exists(os.path.join(run_dir, "config")):
        shutil.rmtree(os.path.join(run_dir, "config"))
    shutil.copytree(os.path.join(RAE, "config"), os.path.join(run_dir, "config"))
    split = os.path.join(run_dir, "data_splits", ds, "test"); os.makedirs(split, exist_ok=True)
    for f in os.listdir(os.path.join(RAE, "data_splits", ds, "test")):
        if f != "navigation_eval.pkl" and not os.path.exists(os.path.join(split, f)):
            os.symlink(os.path.join(RAE, "data_splits", ds, "test", f), os.path.join(split, f))
    pickle.dump([(name, int(t), 8, 8)], open(os.path.join(split, "navigation_eval.pkl"), "wb"))
    cwd = os.getcwd(); os.chdir(run_dir)
    if RAE not in sys.path:
        sys.path.insert(0, RAE)
    import torch
    import planning_eval as PE
    from misc import get_delta_np, normalize_data
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    args = Namespace(exp="config/raenwm.yaml", ckp="0100000", datasets=ds, output_dir=os.path.join(run_dir, "out"), save_preds=False,
                     num_workers=0, batch_size=1, checkpoint_path=CKPT, subset_items=0, subset_seed=0, run_tag="fig",
                     num_samples=120, rollout_stride=1, topk=3, opt_steps=1, num_repeat_eval=1, prior_mix=0.0, backtrack_allow=0.0,
                     prior_beta=0.8, traj_sampler="curve", plot=False, plot_topn=10, score_type="dino")
    ev = PE.WM_Planning_Evaluator(args)
    dso = ev.datasets[ds].dataset
    f_curr, curr_time = dso.index_to_data[0][0], int(dso.index_to_data[0][1])
    assert str(f_curr) == name and curr_time == int(t), (f_curr, curr_time, name, t)
    # ground-truth conditioning, verbatim from EvalDataset.__getitem__
    traj = dso._get_trajectory(f_curr)
    actions, _ = dso._compute_actions(traj, curr_time, np.array([curr_time + 1]))
    actions[:, :2] = normalize_data(actions[:, :2], dso.ACTION_STATS)
    delta = torch.as_tensor(get_delta_np(actions), dtype=torch.float32)[None]
    idxs, obs_image, goal_image, gt_actions, goal_pos = next(iter(ev.datasets[ds]))
    obs_image = obs_image[:, -ev.num_cond:]
    if grid_file is not None:
        from misc import calculate_delta_yaw, unnormalize_data
        g = json.load(open(grid_file)); pts = np.array(g["points"], dtype=np.float64)
        spacing = float(dso.data_config["metric_waypoint_spacing"])
        dn = normalize_data(pts / 8.0 / spacing, dso.ACTION_STATS)                 # planner-space per-step delta
        dl = torch.as_tensor(dn, dtype=torch.float32)[:, None, :].repeat(1, 8, 1)
        dl = torch.cat([dl, calculate_delta_yaw(unnormalize_data(dl, PE.ACTION_STATS_TORCH))], -1)
        goal_img = goal_image.squeeze(1) if goal_image.dim() == 5 else goal_image
        costs = []
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        with torch.no_grad():
            gl = ev.encode_to_latent(goal_img)
            for s0 in range(0, len(dl), 8):                   # small batches: the GPU is shared
                d = dl[s0:s0 + 8]
                lat = ev.autoregressive_rollout_latent(obs_image.repeat(len(d), 1, 1, 1, 1), d, 1, return_sequence=False)
                costs.append(ev.dino_latent_loss(lat, gl.expand(len(d), -1, -1, -1)).float().cpu())
                print(f"[grid {ds}] {s0 + len(d)}/{len(dl)}", flush=True) if (s0 // 8) % 10 == 0 else None
        os.chdir(cwd)
        np.savez(grid_out, points=pts, cost=torch.cat(costs).numpy(), spacing=spacing, seed=seed)
        return {"grid": str(grid_out), "n": int(len(pts)), "spacing_m": spacing}
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        lat = ev.autoregressive_rollout_latent(obs_image, delta, 1, return_sequence=False)
        img = ev.decode_latent_to_img(lat, obs_image.shape[-2], obs_image.shape[-1])
    os.chdir(cwd)
    to8 = lambda x: ((x.float().clamp(-1, 1) * 0.5 + 0.5).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
    from PIL import Image
    os.makedirs(OUT, exist_ok=True)
    Image.fromarray(to8(img[0])).save(f"{OUT}/{ds}_pred224.png")
    Image.fromarray(to8(goal_image[0, 0] if goal_image.dim() == 5 else goal_image[0])).save(f"{OUT}/{ds}_gt224.png")
    return {"trajectory": name, "t": int(t), "delta_len": int(delta.shape[1]), "num_cond": int(ev.num_cond),
            "gt_end_from_dataset_steps": [round(float(v), 3) for v in gt_actions[0, -1, :2].tolist()]}


def main():
    """One dataset per process (RAE-NWM's evaluator initialises torch.distributed once per process)."""
    if sys.argv[1] == "grid":                                  # python -m trnwm.baseline_frames grid <ds>
        ds = sys.argv[2]; A = f"{ROOT}/docs/ijcai/figures/assets_landscape"
        g = json.load(open(f"{A}/grid_{ds}.json"))
        print(ds, run(ds, g["trajectory"], g["t"], grid_file=f"{A}/grid_{ds}.json", grid_out=f"{A}/rae_cost_{ds}.npz"), flush=True)
        return
    ds = sys.argv[1]; assert ds in DSS
    it = json.load(open(SRC))["items"][ds]
    pf = f"{OUT}/provenance.json"
    prov = json.load(open(pf)) if os.path.exists(pf) else {
        "script": "trnwm/trnwm/baseline_frames.py", "model": "RAE-NWM-B (released)", "checkpoint": CKPT, "seed": 0,
        "rollout": "8 autoregressive steps (stride 1), 50 Euler steps", "conditioning": "ground-truth deltas (EvalDataset)", "items": {}}
    prov["items"][ds] = run(ds, it["trajectory"], it["t"])
    print(ds, prov["items"][ds], flush=True)
    json.dump(prov, open(pf, "w"), indent=1)


if __name__ == "__main__":
    main()
