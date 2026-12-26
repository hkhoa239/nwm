"""Interim check of an unfinished W3 (proposal/rae_split_v31.md): python scripts/rae_interim.py CKPT [SEED ...]"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
if __name__ == "__main__":
    torch.cuda.set_per_process_memory_fraction(.5)                      # training shares this GPU
    import trnwm.eval_v26 as E26
    from trnwm import rae_split as R
    from trnwm.final_v30 import WEIGHTS
    from trnwm.config import METRIC_WAYPOINT_SPACING
    from trnwm.fuse import bayes
    from trnwm.itemcache import build
    from trnwm.items import sample
    from trnwm.paper_extra import boot
    ck = Path(sys.argv[1]); step = torch.load(ck, map_location="cpu", weights_only=True)["step"]; O = R.OUT / "interim"; E26.W3 = ck; res = {"W3 step": step}; seeds = [int(a) for a in sys.argv[2:]] or [100]; tag = lambda a, q: a if q == 100 else f"{a}{q}"; ALL = {}
    for q, ds in [(q, ds) for q in seeds for ds in ("scand", "recon", "sacson")]:
        it, ca = O / tag("items", q), O / tag("itemcache", q)
        t0 = time.time()
        if not (it / f"{ds}.json").exists(): sample(ds, 100, it, 8, q, exclude_dir=[R.OUT / "items_test"] + [O / tag("items", e) for e in range(100, q)])
        if not (ca / f"{ds}.npz").exists(): build(ds, 8, it, ca)
        torch.cuda.empty_cache(); f = O / (tag(f"step{step}_{ds}", q if q == 100 else f"_{q}") + ".npz")
        if not f.exists(): np.savez(f, **R.parts(ds, dict(np.load(ca / f"{ds}.npz"))))
        z = np.load(f); gt, u = z["gt"], METRIC_WAYPOINT_SPACING[ds]; P = {}; add = lambda n, p: P.setdefault(n, []).append(R.err(p, gt) / R.MAT[ds])
        for k in range(3):
            mu, lg, s = z[f"mu{k}"], z[f"lg{k}"], z[f"s{k}"]; o = np.argsort(-s, 1)[:, :3]
            nw = bayes(mu, lg, s, 0)
            add("one configuration", R.sized(z, k, R.UNIVERSAL, R.pooled_lik(), u)); add("v30 weights", R.sized(z, k, WEIGHTS[ds], R.lik(ds), u)); add("one configuration, no world model", R.sized(z, k, R.UNIVERSAL, R.pooled_lik(), u, nw))
            add("prior average", nw); add("mean of top 3", np.take_along_axis(mu, o[..., None, None], 1).mean(1))
        ln = np.zeros_like(gt); ln[..., 0] = np.arange(1, 9) * float(z["v_fit"]); add("straight line", ln); E = {n: np.mean(v, 0) for n, v in P.items()}; rng = np.random.default_rng(0)
        ALL[q, ds] = (E, z["traj"]); res[f"{ds} {q}"] = {"n": len(gt), "recordings": len(np.unique(z["traj"])), **{n: [round(float(e.mean()), 3), *np.percentile(boot(e, z["traj"], rng), [2.5, 97.5]).round(3).tolist()] for n, e in E.items()}}; print(ds, q, f"{time.time() - t0:.0f}s", json.dumps(res[f"{ds} {q}"]), flush=True)
    names = list(E); DS = ("recon", "sacson", "scand"); res["pooled"] = {}
    for n in names:
        M = np.array([[ALL[q, ds][0][n].mean() for ds in DS] for q in seeds]); M = np.c_[M, M.mean(1)]; ci = {}; B = []
        for ds in DS: B.append(boot(np.concatenate([ALL[q, ds][0][n] for q in seeds]), np.concatenate([ALL[q, ds][1] for q in seeds]), np.random.default_rng(0)))
        ci = [np.percentile(b, [2.5, 97.5]).round(3).tolist() for b in B + [np.mean(B, 0)]]
        res["pooled"][n] = {"columns": [*DS, "mean"], "per_seed": M.round(3).tolist(), "mean": M.mean(0).round(3).tolist(), "sd_over_seeds": M.std(0, ddof=1).round(3).tolist() if len(seeds) > 1 else None, "ci95": ci}; print(n, json.dumps(res["pooled"][n]))
    json.dump(res, open(O / f"step{step}{'_seeds' if len(seeds) > 1 else ''}.json", "w"), indent=1); print("ALL DONE")
