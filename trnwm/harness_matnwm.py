"""Experiment 1 (pre-registered in proposal/solutions_v4.md, "Experiment 1"): TR-NWM's world model inside MatNWM's
planning harness. Everything except the world model follows RAE-NWM's planning_eval.generate_actions as released (=
MatNWM §4): curve sampler (3 control points, N(mu, sigma) with RAE-NWM's data_hyperparams_plan.yaml), linear
interpolation to 8 steps, ACTION_STATS unnormalization, step yaws from the step directions plus a terminal bias * pi,
120 candidates, one CEM round, plan = mean of the top 3 in control-point space. Only the terminal frame is scored.

Scorers (same candidates within an evaluation seed, so comparisons between scorers are paired):
  E2   TR-NWM world model: transport + residual render at the candidate's terminal pose, DINO-feature cosine to the goal
  E2T  transport only (no residual)
Model-free controls (harness fidelity, MatNWM Table S14 definitions): CEM prior mean; random shooting (mean of 3 random
candidates, 20 repetitions); oracle (mean ATE of the 3 ground-truth-closest candidates of a fresh 120-candidate draw).

Columns: recon, sacson, sacson_cal (forward speed v0 = 0.896 step units/step, MatNWM), scand. ATE in MatNWM step units
(RECON 0.25, SACSoN 0.255, SCAND 0.36 m). 500 frozen items per dataset, evaluation seeds 0, 1, 2.

python -m trnwm.harness_matnwm --out runs/v10/exp1/eval.npz
"""
import os
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .config import RUNS
from .eval_items import Index
from .eval_offline import load_models
from .goal import expert2_scores
from .metrics import metric_errors, nwm_ate_rpe
from .prepare import load_calib

RAE = Path((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/external/raenwm"))
SP = {"recon": 0.25, "sacson": 0.255, "scand": 0.36}             # RAE-NWM data_config.yaml metric_waypoint_spacing
V0_SACSON_CAL = 0.896                                            # MatNWM Tab. S14: fitted mean step progress, SACSoN
COLUMNS = ("recon", "sacson", "sacson_cal", "scand")
N_CAND, TOPK, N_CTRL, T_STEPS = 120, 3, 3, 8


def action_stats():
    s = yaml.safe_load(open(RAE / "config" / "data_config.yaml"))["action_stats"]
    return {k: torch.tensor(v, dtype=torch.float32) for k, v in s.items()}


def mu_sigma(col):
    hp = yaml.safe_load(open(RAE / "config" / "data_hyperparams_plan.yaml"))
    ds = "sacson" if col == "sacson_cal" else col
    mu = torch.tensor(hp[ds]["mu"], dtype=torch.float32); sig = torch.tensor(hp[ds]["var_scale"], dtype=torch.float32)
    if col == "sacson_cal":
        mu = mu.clone(); mu[0] = V0_SACSON_CAL / 64.0          # unnormalize: ((m + 1) / 2) * 128 - 64 = 64 m step units
    return mu, sig


# ---- verbatim re-implementations of RAE-NWM misc.py (unit-tested against the originals: tests/test_harness_matnwm.py)
def unnormalize_data(ndata, stats):
    ndata = (ndata + 1) / 2
    return ndata * (stats["max"].to(ndata) - stats["min"].to(ndata)) + stats["min"].to(ndata)


def calculate_delta_yaw(unnorm_actions):
    yaw = torch.atan2(unnorm_actions[..., 1], unnorm_actions[..., 0]).unsqueeze(-1)
    dy = torch.cat((torch.zeros(yaw.shape[0], 1, yaw.shape[2]).to(yaw.device), yaw), dim=1)
    return dy[:, 1:, :] - dy[:, :-1, :]


def ctrl_to_plan(ctrl, stats):
    """ctrl (N, 3, 3) control points -> positions (N, 8, 2) in step units and end yaw (N,), as generate_actions."""
    d = F.interpolate(ctrl[..., :2].permute(0, 2, 1), size=T_STEPS, mode="linear", align_corners=True).permute(0, 2, 1)
    u = unnormalize_data(d, stats)
    yaw = calculate_delta_yaw(u)[..., 0].sum(1) + ctrl[:, -1, 2] * np.pi
    return torch.cumsum(u, dim=1), yaw


def item_tensors(z, calib, sl, dev):
    s = calib.get("depth_scale", 1.0)
    T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)
    fc = T(z["feats_c"][sl].astype(np.float32)); fg = T(z["feats_g"][sl].astype(np.float32))
    dc = T(z["depth_c"][sl].astype(np.float32)) * s
    B = fc.shape[0]
    K = torch.tensor(calib["K_norm"], dtype=torch.float32)
    h, p = float(calib["height_m"]) * s, float(calib["pitch_rad"])
    cal = (K[None].expand(B, -1).to(dev), torch.full((B,), h, device=dev), torch.full((B,), p, device=dev))
    return fc, fg, dc, cal


def ate_units(pos_units, gt_units):
    return float(nwm_ate_rpe(pos_units.astype(np.float64), gt_units.astype(np.float64))[0])


@torch.no_grad()
def run_column(col, residual, seeds, cache, dev="cuda", bs=10, n_items=0):
    ds = "sacson" if col == "sacson_cal" else col
    z = dict(np.load(Path(cache) / f"{ds}.npz"))
    N = len(z["t"]) if not n_items else min(n_items, len(z["t"]))
    calib = load_calib(ds); ix = Index(ds); sp = SP[ds]; stats = action_stats(); mu0, sig0 = mu_sigma(col)
    gt = [ix.local_path(int(z["traj"][k]), int(z["t"][k]), 8) for k in range(N)]
    gt_u = np.stack([g[0] for g in gt]) / sp; gt_yaw = np.array([g[1] for g in gt])
    # CEM prior mean (deterministic)
    pm_pos, pm_yaw = ctrl_to_plan(mu0.expand(1, N_CTRL, 3).clone(), stats)
    pm = pm_pos[0].numpy()
    res = {"prior_mean": np.array([ate_units(pm, gt_u[k]) for k in range(N)])}
    out = {k: np.zeros((len(seeds), N)) for k in ("E2", "E2T", "random", "oracle")}
    head = {k: np.zeros((len(seeds), N)) for k in ("E2", "E2T")}
    plans = {k: np.zeros((len(seeds), N, T_STEPS, 2), np.float32) for k in ("E2", "E2T")}
    t_score = {"E2": 0.0, "E2T": 0.0}
    for si, sd in enumerate(seeds):
        g = torch.Generator().manual_seed(1000 * sd + COLUMNS.index(col))
        for a in range(0, N, bs):
            sl = slice(a, min(a + bs, N)); B = sl.stop - sl.start
            ctrl = torch.randn(B, N_CAND, N_CTRL, 3, generator=g) * sig0 + mu0         # as generate_actions (per item)
            pos, yaw = ctrl_to_plan(ctrl.flatten(0, 1), stats)
            pos = pos.view(B, N_CAND, T_STEPS, 2); yaw = yaw.view(B, N_CAND)
            ends = torch.cat([pos[:, :, -1] * sp, yaw[..., None]], -1).to(dev)           # metric terminal pose (x fwd, y left, yaw)
            fc, fg, dc, cal = item_tensors(z, calib, sl, dev)
            for tag, r in (("E2", residual), ("E2T", None)):
                torch.cuda.synchronize(); t0 = time.perf_counter()
                s2 = expert2_scores(fc, dc, cal, fg, cal, ends, r)                         # higher = more goal-like
                torch.cuda.synchronize(); t_score[tag] += time.perf_counter() - t0
                top = s2.float().topk(TOPK, dim=1).indices.cpu()
                for b in range(B):
                    c = ctrl[b, top[b]].mean(0, keepdim=True)                              # CEM: mean of the top 3 (1 round)
                    p_, y_ = ctrl_to_plan(c, stats)
                    k = a + b
                    out[tag][si, k] = ate_units(p_[0].numpy(), gt_u[k])
                    head[tag][si, k] = metric_errors(p_[0].numpy() * sp, float(y_[0]), gt_u[k] * sp, gt_yaw[k])[2]
                    plans[tag][si, k] = p_[0].numpy()
            # model-free controls on the same candidate draw (random) and a fresh draw (oracle, as MatNWM)
            fresh = torch.randn(B, N_CAND, N_CTRL, 3, generator=g) * sig0 + mu0
            fpos, _ = ctrl_to_plan(fresh.flatten(0, 1), stats); fpos = fpos.view(B, N_CAND, T_STEPS, 2).numpy()
            pos_np = pos.numpy()
            for b in range(B):
                k = a + b
                rr = []
                for _ in range(20):
                    j = torch.randperm(N_CAND, generator=g)[:TOPK].numpy()
                    rr.append(ate_units(pos_np[b, j].mean(0), gt_u[k]))
                out["random"][si, k] = np.mean(rr)
                a_all = np.array([ate_units(fpos[b, j], gt_u[k]) for j in range(N_CAND)])
                out["oracle"][si, k] = np.sort(a_all)[:TOPK].mean()
        print(f"[exp1] {col} seed {sd}: " + ", ".join(f"{k} {v[si].mean():.3f}" for k, v in out.items()) + f", prior_mean {res['prior_mean'].mean():.3f}", flush=True)
    for k, v in out.items():
        res[k] = v.mean(0)
    return {"ate": res, "ate_per_seed": {k: v.mean(1).tolist() for k, v in out.items()}, "heading_deg": {k: v.mean(0) for k, v in head.items()},
            "plans": plans, "traj": np.asarray(z["traj"][:N]), "items_sha256": str(z["items_sha256"]),
            "score_seconds_per_item": {k: v / (len(seeds) * N) for k, v in t_score.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default=str(RUNS / "v4" / "itemcache_matnwm500"))
    ap.add_argument("--cols", nargs="+", default=list(COLUMNS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n", type=int, default=0, help="first n items (smoke test)")
    a = ap.parse_args()
    tb = json.load(open(RUNS / "v3" / "tune_speedprior.json"))
    residual, _ = load_models(tb["residual"], None, "cuda")             # v3's world model (seed 0)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    summary = {}
    arrays = {}
    for col in a.cols:
        r = run_column(col, residual, a.seeds, a.cache, n_items=a.n)
        summary[col] = {"n": len(r["traj"]), "items_sha256": r["items_sha256"], "mean_ate": {k: float(v.mean()) for k, v in r["ate"].items()},
                        "ate_per_seed": r["ate_per_seed"], "heading_deg": {k: float(v.mean()) for k, v in r["heading_deg"].items()},
                        "score_seconds_per_item": r["score_seconds_per_item"]}
        for k, v in r["ate"].items():
            arrays[f"{col}/ate/{k}"] = v
        for k, v in r["heading_deg"].items():
            arrays[f"{col}/head/{k}"] = v
        for k, v in r["plans"].items():
            arrays[f"{col}/plans/{k}"] = v
        arrays[f"{col}/traj"] = r["traj"]
        np.savez(out, **arrays)
        json.dump(summary, open(out.with_suffix(".json"), "w"), indent=1)
    print(json.dumps({c: s["mean_ate"] for c, s in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
