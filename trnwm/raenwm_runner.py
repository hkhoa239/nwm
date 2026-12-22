"""R3: run the released RAE-NWM-B through its OWN planning code (external/raenwm/planning_eval.py, unchanged) on a given
item list, and save per-item plans (pre-registered in proposal/solutions_v4.md, "R3").

Only the result logging differs from RAE-NWM's `evaluate()`: we call its `generate_actions` (the CEM planner) exactly as
its loop does and store each item's plan and ground truth, so paired comparisons on identical items are possible.
Harness = RAE-NWM's run_plan.sh = MatNWM §4: 120 candidates, curve sampler (3 control points), top-3 mean, 1 CEM round,
1 rollout per candidate, DINO latent cost.

Run as a separate process per (dataset, variant), with PYTHONPATH including envs/raenwm_pkgs:
python -m trnwm.raenwm_runner --ds recon --items runs/v4/items_matnwm500/recon.json --num_steps 5 --seed 0 --out X.npz
"""
import argparse
import json
import os
import pickle
import random
import shutil
import sys
import time
from argparse import Namespace

import numpy as np

RAE = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/external/raenwm")
WORK = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/runs/v8/raenwm_work")
CKPT = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/data/checkpoints/raenwm/raenwm_b.pth.tar")
NWM_SPLITS = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/external/nwm/data_splits")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=["recon", "sacson", "scand"])
    ap.add_argument("--items", default=None, help="our frozen item-list json; omit with --nwm100")
    ap.add_argument("--nwm100", action="store_true", help="use NWM's predefined 100-item navigation_eval.pkl (reproduction check)")
    ap.add_argument("--n_items", type=int, default=0, help="first N items of the list (0 = all)")
    ap.add_argument("--num_steps", type=int, default=5, help="transport time points (5 = 4 Euler NFEs; 50 = default 49)")
    ap.add_argument("--mu_fwd", type=float, default=None, help="override forward CEM mean (normalized units); None = as released")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    run_dir = os.path.join(WORK, f"run_{a.ds}_s{a.num_steps}_seed{a.seed}_{'nwm100' if a.nwm100 else 'ours'}{'_cal' if a.mu_fwd is not None else ''}")
    os.makedirs(run_dir, exist_ok=True)
    # per-run working directory: RAE-NWM reads config/ and data_splits/ relative to the CWD
    for name in ("RAE", "data", "models"):
        dst = os.path.join(run_dir, name)
        if not os.path.exists(dst):
            os.symlink(os.path.join(WORK, name), dst)
    if os.path.exists(os.path.join(run_dir, "config")):
        shutil.rmtree(os.path.join(run_dir, "config"))
    shutil.copytree(os.path.join(RAE, "config"), os.path.join(run_dir, "config"))
    import yaml
    cfg = yaml.safe_load(open(os.path.join(run_dir, "config", "raenwm.yaml")))
    cfg["transport"]["num_steps"] = a.num_steps
    yaml.safe_dump(cfg, open(os.path.join(run_dir, "config", "raenwm_run.yaml"), "w"))
    if a.mu_fwd is not None:
        hp = yaml.safe_load(open(os.path.join(run_dir, "config", "data_hyperparams_plan.yaml")))
        hp[a.ds]["mu"][0] = float(a.mu_fwd)
        yaml.safe_dump(hp, open(os.path.join(run_dir, "config", "data_hyperparams_plan.yaml"), "w"))
    split = os.path.join(run_dir, "data_splits", a.ds, "test"); os.makedirs(split, exist_ok=True)
    for f in os.listdir(os.path.join(RAE, "data_splits", a.ds, "test")):
        if f != "navigation_eval.pkl" and not os.path.exists(os.path.join(split, f)):
            os.symlink(os.path.join(RAE, "data_splits", a.ds, "test", f), os.path.join(split, f))
    if a.nwm100:
        src = os.path.join(NWM_SPLITS, "tartan_drive" if a.ds == "tartan" else a.ds, "test", "navigation_eval.pkl")
        items = [tuple(x) for x in pickle.load(open(src, "rb"))]
    else:
        items = [(n, int(t), 8, 8) for n, t in json.load(open(a.items))["items"]]
    # keep only items whose context and goal frames exist in our data release (NWM's SACSoN set: 77 of 100)
    root = os.path.join(WORK, "data", a.ds)
    n0 = len(items)
    items = [it for it in items if all(os.path.exists(os.path.join(root, str(it[0]), f"{s}.jpg")) for s in range(int(it[1]) - 3, int(it[1]) + int(it[3]) + 1))]
    print(f"[items] {a.ds}: {len(items)} of {n0} items have all frames", flush=True)
    if a.n_items:
        items = items[: a.n_items]
    pickle.dump(items, open(os.path.join(split, "navigation_eval.pkl"), "wb"))
    os.chdir(run_dir)
    sys.path.insert(0, RAE)
    import torch
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    import planning_eval as PE
    args = Namespace(exp="config/raenwm_run.yaml", ckp="0100000", datasets=a.ds, output_dir=os.path.join(run_dir, "out"), save_preds=False,
                     num_workers=6, batch_size=a.batch_size, checkpoint_path=CKPT, subset_items=0, subset_seed=0, run_tag=f"seed{a.seed}",
                     num_samples=120, rollout_stride=1, topk=3, opt_steps=1, num_repeat_eval=1, prior_mix=0.0, backtrack_allow=0.0,
                     prior_beta=0.8, traj_sampler="curve", plot=False, plot_topn=10, score_type="dino")
    ev = PE.WM_Planning_Evaluator(args)
    # RAE-NWM's planner hard-codes sample_ode(..., num_steps=50) (planning_eval.py:451) and ignores the config. To run
    # MatNWM's few-step schedule without editing RAE-NWM's file, override only that argument at call time.
    _orig_sample_ode = ev.sampler.sample_ode

    def _sample_ode_nsteps(*args_, **kw):
        kw["num_steps"] = a.num_steps
        return _orig_sample_ode(*args_, **kw)
    ev.sampler.sample_ode = _sample_ode_nsteps
    ds_obj = ev.datasets[a.ds].dataset
    rec = {"idx": [], "pred": [], "pred_yaw": [], "gt": [], "goal": [], "ate_evo": []}
    t0 = time.time()
    with torch.no_grad():
        for (idxs, obs_image, goal_image, gt_actions, goal_pos) in ev.datasets[a.ds]:
            obs_image = obs_image[:, -ev.num_cond:]
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                pred_actions, pred_yaw = ev.generate_actions(None, a.ds, idxs, obs_image, goal_image, gt_actions, ev.config["trajectory_eval_len_traj_pred"])
            for i in range(len(obs_image)):
                # RAE-NWM's eval_metrics uses an older evo API (ape(est_name=...)); score with our metric code, which is
                # unit-tested identical to that evo call (translation APE RMSE, no alignment; tests/test_core.py).
                from trnwm.metrics import nwm_ate_rpe
                ate, _ = nwm_ate_rpe(pred_actions[i, :, :2].float().cpu().numpy().astype(np.float64), gt_actions[i, :, :2].float().cpu().numpy().astype(np.float64))
                rec["idx"].append(int(idxs.flatten()[i])); rec["pred"].append(pred_actions[i, :, :2].float().cpu().numpy())
                rec["pred_yaw"].append(float(pred_yaw[i])); rec["gt"].append(gt_actions[i, :, :2].float().cpu().numpy())
                rec["goal"].append(goal_pos[i, 0].float().cpu().numpy()); rec["ate_evo"].append(float(ate))
            print(f"[{a.ds}] {len(rec['idx'])}/{len(items)} items, {(time.time() - t0) / len(rec['idx']):.2f} s/item, running ATE {np.mean(rec['ate_evo']):.3f}", flush=True)
    idx = np.array(rec["idx"]); keep = np.unique(idx, return_index=True)[1]                 # DistributedSampler may pad
    names = [ds_obj.index_to_data[i][0] for i in idx[keep]]; times = [int(ds_obj.index_to_data[i][1]) for i in idx[keep]]
    np.savez(a.out, idx=idx[keep], names=np.array(names), t=np.array(times), pred=np.stack(rec["pred"])[keep], pred_yaw=np.array(rec["pred_yaw"])[keep],
             gt=np.stack(rec["gt"])[keep], goal=np.stack(rec["goal"])[keep], ate_evo=np.array(rec["ate_evo"])[keep],
             seconds_per_item=(time.time() - t0) / max(len(idx), 1), num_steps=a.num_steps, mu_fwd=np.nan if a.mu_fwd is None else a.mu_fwd, seed=a.seed)
    print(f"saved {a.out}: {len(keep)} items, mean evo ATE {np.mean(np.array(rec['ate_evo'])[keep]):.3f}", flush=True)


if __name__ == "__main__":
    main()
