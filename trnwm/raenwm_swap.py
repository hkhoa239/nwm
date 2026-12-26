"""RAE-NWM and PolarNWM with planners and world models swapped, on 100 test items per dataset of RAE-NWM's split (proposal/raenwm_swap_v31.md).
All with TRNWM_ROOT=rae_root. One file per item: resumable. The GPU is shared: hard memory cap, and this process exits (code 3) when little memory is free.

~/venvs/nwm/bin/python   -m trnwm.raenwm_swap own DS N STRIDE   # cell 1: the authors' planner; STRIDE 1 released, 8 one jump -> runs/v31/swap/own<STRIDE>/<ds>/<k>.npz
~/venvs/nwm/bin/python   -m trnwm.raenwm_swap paths SET DS N    # RAE-NWM scores of the 64 prior paths (seed 0), one jump; SET dev|test
~/venvs/trnwm/bin/python -m trnwm.raenwm_swap w3 DS N           # cell 3: W3 scores of the same 120 candidates
~/venvs/trnwm/bin/python -m trnwm.raenwm_swap beta | report | onejump     # CPU
"""
import json
import os
import sys
import threading
import time

import numpy as np

from .config import METRIC_WAYPOINT_SPACING, RUNS

O31 = RUNS / "v31"; O = O31 / "swap"; DS3 = ("recon", "sacson", "scand"); BETAS = [5 * 2 ** k for k in range(10)]; CAP_GB, FREE_GB = 6.0, 2.5
RU = {"recon": .25, "sacson": .255, "scand": .36}                     # metres per step in RAE-NWM's actions (its data_config.yaml); PolarNWM's own unit on SCAND is 0.38


def guard():
    """never the reason that another GPU job runs out of memory"""
    import torch
    tot = torch.cuda.mem_get_info()[1]; torch.cuda.set_per_process_memory_fraction(CAP_GB * 1e9 / tot)
    def watch():
        while True:
            if torch.cuda.mem_get_info()[0] < FREE_GB * 1e9: print("low GPU memory: stepping aside", flush=True); os._exit(3)
            time.sleep(1)
    threading.Thread(target=watch, daemon=True).start()


def items(st, ds): return [(str(n), int(t)) for n, t in json.load(open(O31 / f"items_{st}" / f"{ds}.json"))["items"]]


def save(f, **k): f.parent.mkdir(parents=True, exist_ok=True); tmp = f.with_suffix(".tmp.npz"); np.savez(tmp, **k); tmp.rename(f)


def runner(ds, it):
    import torch
    guard()
    from . import raenwm_v30 as V
    V.CHUNK = 20; V.OUT = O; R = V.Runner(ds, it); ro = R.ev.autoregressive_rollout_latent
    def rec(o, d, st, return_sequence=True):
        if len(o) > 1: R.full = d.float().cpu().numpy()            # x, y (normalised) and turn per step, terminal turn included
        return ro(o, d, st, return_sequence)
    R.ev.autoregressive_rollout_latent = rec; return R, torch


def own(ds, n, stride):
    it = items("test", ds); z = np.load(O31 / f"test_{ds}.npz"); f = lambda k: O / f"own{stride}" / ds / f"{k:03d}.npz"; todo = [k for k in range(n) if not f(k).exists()]; print(ds, len(todo), "items to run", flush=True)
    if not todo: return
    R, torch = runner(ds, it); u = RU[ds]
    for k in todo:
        xy, gt, sec = R.item(k, 4, stride); assert np.abs(gt - z["gt"][k]).max() < .04 * u, ("path mismatch", k); save(f(k), xy=xy, loss=R.loss, cand=R.full, sec=sec, traj=z["traj"][k], t=z["t"][k])
        print(f"own{stride}", ds, k, f"{sec:.1f}s peak {torch.cuda.max_memory_reserved() / 1e9:.1f}GB", flush=True)


def paths(st, ds, n):
    it = items(st, ds); z = np.load(O31 / f"{st}_{ds}.npz"); f = lambda k: O / f"paths_{st}" / ds / f"{k:03d}.npz"; todo = [k for k in range(n) if not f(k).exists()]; print(st, ds, len(todo), "items to run", flush=True)
    if not todo: return
    R, torch = runner(ds, it); u = RU[ds]; ev = R.ev
    from misc import calculate_delta_yaw
    for k in todo:
        t0 = time.time(); R.nfe = 4; ev.args.rollout_stride = 8; torch.manual_seed(k); _, obs, goal, gt, _ = [x[None] for x in R.D[k]]; assert np.abs(gt[0, :, :2].numpy() * u - z["gt"][k]).max() < .04 * u, ("path mismatch", k)
        p = torch.from_numpy(z["mu0"][k]).float() / u; d = torch.diff(torch.cat([p[:, :1] * 0, p], 1), dim=1); dl = torch.cat([d / 64, calculate_delta_yaw(d)], -1).cuda()        # steps -> normalised by action_stats +-64
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pr = ev.autoregressive_rollout_latent(obs[:, -4:].repeat(len(dl), 1, 1, 1, 1), dl, 8, return_sequence=False); g = ev.encode_to_latent(goal.squeeze(1) if goal.dim() == 5 else goal); l = ev.dino_latent_loss(pr, g.repeat(len(dl), 1, 1, 1))
        save(f(k), loss=l.float().cpu().numpy(), traj=z["traj"][k], t=z["t"][k]); print("paths", st, ds, k, f"{time.time() - t0:.1f}s peak {torch.cuda.max_memory_reserved() / 1e9:.1f}GB", flush=True)


def w3(ds, n):
    """endpoint and heading of each candidate as RAE-NWM's model receives them, scored as PolarNWM scores its own paths"""
    import torch
    from .collect_cands import score
    from .eval_v26 import W3, Index, load_calib, load_models, run_cfg, speeds
    from .goal import expert2_scores
    guard(); c = dict(np.load(O31 / "itemcache" / "test" / f"{ds}.npz")); z = np.load(O31 / f"test_{ds}.npz"); c = {k: (v[:n] if getattr(v, "ndim", 0) and len(v) == len(z["t"]) else v) for k, v in c.items()}; ix = Index(ds); c["names"] = [str(ix.idx["names"][int(i)]) for i in c["traj"]]; u = RU[ds]
    C = np.stack([np.load(O / "own8" / ds / f"{k:03d}.npz")["cand"] for k in range(n)]); xy = np.cumsum(C[..., :2] * 64, 2) * u; E = torch.from_numpy(np.concatenate([xy[:, :, -1], C[..., 2].sum(-1)[..., None]], -1)).float().cuda()
    w, pr = load_models(str(W3), str(RUNS / "v24/prior_new_s0/prior.pt"), "cuda"); at = [0]
    def cand(p_, w_, ctx):
        b = len(ctx["feat_c"]); e = E[at[0]:at[0] + b]; at[0] += b; return (expert2_scores(ctx["feat_c"], ctx["depth_c"], ctx["cal_c"], ctx["feat_g"], ctx["cal_g"], e, w_).float().cpu().numpy(),)
    with torch.no_grad():
        go = lambda h: run_cfg(ds, c, load_calib(ds), w, pr, h, speeds(ds, c, "NEW"), ix.train_fit_speed())[2]; s = np.concatenate([a[0] for a in go(cand)]); r = go(score); chk = np.concatenate([a[2] for a in r])
    print(ds, "stored W3 scores of the prior paths reproduced to", float(np.abs(chk - z["s0"][:n]).max()), flush=True); assert np.abs(chk - z["s0"][:n]).max() < 5e-3; save(O / f"w3_{ds}.npz", s=s)


def ours(z, ds, n, s, beta):
    """our planner, prior seed 0, no world-model cue in the distance step"""
    from .fuse import bayes
    from .rae_split import lik, sized
    W = json.load(open(O31 / "weights.json"))[ds]["weights"]; q = {k: (z[k][:n] if z[k].ndim else z[k]) for k in z.files}; return sized(q, 0, (W[0], 0, W[2], W[3]), lik(ds), METRIC_WAYPOINT_SPACING[ds], bayes(q["mu0"], q["lg0"], s, beta))


def rae_scores(st, ds, n, z):
    F = [np.load(O / f"paths_{st}" / ds / f"{k:03d}.npz") for k in range(n)]; assert all(f["traj"] == a and f["t"] == b for f, a, b in zip(F, z["traj"], z["t"])); return -np.stack([f["loss"] for f in F])


def beta(n=30):
    from .rae_split import MAT, err
    f = O / "beta.json"; assert not f.exists(); T = {b: [] for b in BETAS}
    for ds in DS3:
        z = np.load(O31 / f"dev_{ds}.npz"); s = rae_scores("dev", ds, n, z)
        for b in BETAS: T[b].append(float(err(ours(z, ds, n, s, b), z["gt"][:n]).mean() / MAT[ds]))
    m = {b: float(np.mean(v)) for b, v in T.items()}; b = min(m, key=m.get); json.dump({"beta": b, "dev_ate": T, "mean": m}, open(f, "w"), indent=1); print("beta", b, m)


def report(n=100):
    from .paper_extra import boot
    from .rae_split import MAT, err, lik, sized
    b = json.load(open(O / "beta.json"))["beta"]; W = json.load(open(O31 / "weights.json")); R, D = {"items": n, "beta": b}, {}; PAIRS = (("PolarNWM", "1 RAE model, their planner, released"), ("PolarNWM", "1 RAE model, their planner, one jump"), ("4 W3, our planner", "2 RAE model, our planner"), ("3 W3, their planner", "1 RAE model, their planner, one jump"), ("2 RAE model, our planner", "1 RAE model, their planner, one jump"), ("4 W3, our planner", "3 W3, their planner"), ("1 RAE model, their planner, one jump", "their sampler, mean"), ("1 RAE model, their planner, released", "their sampler, mean"))
    for ds in DS3:
        z = np.load(O31 / f"test_{ds}.npz"); gt = z["gt"][:n]; u = METRIC_WAYPOINT_SPACING[ds]; q = {k: (z[k][:n] if z[k].ndim else z[k]) for k in z.files}; F, F1 = ([np.load(O / o / ds / f"{k:03d}.npz") for k in range(n)] for o in ("own8", "own1")); assert all(f["traj"] == g["traj"] == a and f["t"] == g["t"] == t and np.abs(f["cand"] - g["cand"]).max() < 1e-6 for f, g, a, t in zip(F, F1, z["traj"], z["t"]))
        C = np.cumsum(np.stack([f["cand"][..., :2] for f in F]) * 64, 2) * RU[ds]; top = lambda s: np.take_along_axis(C, np.argsort(-s, 1)[:, :3, None, None], 1).mean(1); own_, rel = (np.stack([f["xy"] for f in q_]) for q_ in (F, F1)); assert np.abs(top(-np.stack([f["loss"] for f in F])) - own_).max() < .02
        ln = np.zeros_like(gt); ln[..., 0] = np.arange(1, 9) * float(z["v_fit"]); e = lambda *P: np.mean([err(p, gt) for p in P], 0) / MAT[ds]
        E = {"PolarNWM": e(*[sized(q, k, tuple(W[ds]["weights"]), lik(ds), u) for k in range(3)]), "1 RAE model, their planner, one jump": e(own_), "1 RAE model, their planner, released": e(rel), "2 RAE model, our planner": e(ours(z, ds, n, rae_scores("test", ds, n, z), b)), "3 W3, their planner": e(top(np.load(O / f"w3_{ds}.npz")["s"])), "4 W3, our planner": e(ours(z, ds, n, q["s0"], 80)),
             "their sampler, mean": e(C.mean(1)), "their sampler, three random": e(*[C[:, 3 * j:3 * j + 3].mean(1) for j in range(20)]), "straight line": e(ln)}
        R[ds] = {"recordings": len(np.unique(q["traj"])), "ate": {k: float(v.mean()) for k, v in E.items()}}
        for x, y in PAIRS: d = E[x] - E[y]; bs = boot(d, q["traj"], np.random.default_rng(0)); R[ds][f"{x} - {y}"] = [float(d.mean()), *np.percentile(bs, [2.5, 97.5]).tolist()]; D.setdefault(f"{x} - {y}", []).append((d.mean(), bs))
    R["mean of 3"] = {"ate": {k: float(np.mean([R[d]["ate"][k] for d in DS3])) for k in R["recon"]["ate"]}, **{k: [float(np.mean([a for a, _ in v])), *np.percentile(np.mean([x for _, x in v], 0), [2.5, 97.5]).tolist()] for k, v in D.items()}}
    json.dump(R, open(O / "results.json", "w"), indent=1)
    for d in (*DS3, "mean of 3"): print(d, *[f"\n   {k}: " + (str({a: round(x, 3) for a, x in v.items()}) if isinstance(v, dict) else str(np.round(v, 3).tolist())) for k, v in R[d].items()])


def onejump(n=100):
    """the part that finished before the run was stopped: cell 1, one jump, against PolarNWM -> results_onejump.json"""
    from .paper_extra import boot
    from .rae_split import MAT, err, lik, sized
    W = json.load(open(O31 / "weights.json")); R, D = {"items per dataset": n, "setting": "4 Euler evaluations, one direct 8-step prediction"}, {}
    for ds in DS3:
        z = np.load(O31 / f"test_{ds}.npz"); q = {k: (z[k][:n] if z[k].ndim else z[k]) for k in z.files}; gt = q["gt"]; u = METRIC_WAYPOINT_SPACING[ds]; F = [np.load(O / "own8" / ds / f"{k:03d}.npz") for k in range(n)]; assert all(f["traj"] == a and f["t"] == t for f, a, t in zip(F, q["traj"], q["t"]))
        C = np.cumsum(np.stack([f["cand"][..., :2] for f in F]) * 64, 2) * RU[ds]; ln = np.zeros_like(gt); ln[..., 0] = np.arange(1, 9) * float(z["v_fit"]); e = lambda *P: np.mean([err(p, gt) for p in P], 0) / MAT[ds]
        E = {"PolarNWM": e(*[sized(q, k, tuple(W[ds]["weights"]), lik(ds), u) for k in range(3)]), "RAE-NWM": e(np.stack([f["xy"] for f in F])), "RAE-NWM candidates, mean": e(C.mean(1)), "straight line": e(ln)}; R[ds] = {"ate": {k: float(v.mean()) for k, v in E.items()}, "closer": float((E["PolarNWM"] < E["RAE-NWM"]).mean())}
        for x, y in (("PolarNWM", "RAE-NWM"), ("RAE-NWM", "RAE-NWM candidates, mean")): d = E[x] - E[y]; bs = boot(d, q["traj"], np.random.default_rng(0)); R[ds][f"{x} - {y}"] = [float(d.mean()), *np.percentile(bs, [2.5, 97.5]).tolist()]; D.setdefault(f"{x} - {y}", []).append((d.mean(), bs))
    R["mean of 3"] = {"ate": {k: float(np.mean([R[d]["ate"][k] for d in DS3])) for k in R["recon"]["ate"]}, **{k: [float(np.mean([a for a, _ in v])), *np.percentile(np.mean([x for _, x in v], 0), [2.5, 97.5]).tolist()] for k, v in D.items()}}
    json.dump(R, open(O / "results_onejump.json", "w"), indent=1); print(json.dumps(R, indent=1))


if __name__ == "__main__": a = sys.argv[1:]; {"onejump": onejump, "own": lambda: own(a[1], int(a[2]), int(a[3])), "paths": lambda: paths(a[1], a[2], int(a[3])), "w3": lambda: w3(a[1], int(a[2])), "beta": beta, "report": report}[a[0]]()
