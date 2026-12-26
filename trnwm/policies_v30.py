"""Released GNM, ViNT and NoMaD checkpoints on the paper's 500 test items per dataset (proposal/policies_v30.md).

Plans come from trnwm.eval_policies.regress (GNM, ViNT) and trnwm.eval_nomad.sample (NoMaD, first of 8 samples, seeds 0-2), both unchanged.

~/venvs/nwm/bin/python -m trnwm.policies_v30 check    # earlier draw, must reproduce runs/policies/matnwm500.json
~/venvs/nwm/bin/python -m trnwm.policies_v30 run      # GPU, once -> runs/policies_v30/plans_<ds>.npz (metres)
~/venvs/trnwm/bin/python -m trnwm.policies_v30 report # CPU -> runs/policies_v30/results.json
"""
import json
import sys

import numpy as np

from .config import METRIC_WAYPOINT_SPACING, RUNS

OUT = RUNS / "policies_v30"; DS3 = ("recon", "sacson", "scand"); POL = ("gnm", "vint", "nomad")
SRC = {**{d: RUNS / "v30_test" / f"new500_{d}.npz" for d in DS3}, "go_stanford": RUNS / "go_calib" / "test" / "fig.npz"}


def plans(name, sets):
    """sets: {key: (dataset, traj, t)} -> {key: (seeds, N, 8, 2) metres}"""
    import torch
    import yaml
    from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

    from .eval_items import Index
    from .eval_nomad import SEEDS, sample
    from .eval_policies import regress
    from .latency_policies import VNT, load
    s = yaml.safe_load(open(f"{VNT}/train/vint_train/data/data_config.yaml"))["action_stats"]; st = torch.tensor([s["min"], s["max"]], dtype=torch.float32, device="cuda")
    m, cfg, miss = load(name); assert not miss.missing_keys and not miss.unexpected_keys; sched = DDPMScheduler(num_train_timesteps=10, beta_schedule="squaredcos_cap_v2", clip_sample=True, prediction_type="epsilon"); R = {}
    for key, (ds, tr, t) in sets.items():
        nm = Index(ds).idx["names"]; items = [(str(nm[int(i)]), int(u)) for i, u in zip(tr, t)]; sp = METRIC_WAYPOINT_SPACING[ds]
        R[key] = (np.stack([sample(m, cfg, sched, ds, items, sd, st)[:, 0] for sd in SEEDS]) if name == "nomad" else regress(m, cfg, ds, items)[None]) * sp; print(name, key, R[key].shape, flush=True)
    del m; torch.cuda.empty_cache(); return R


def check():
    from .eval_items import Index
    old = json.load(open(RUNS / "policies" / "matnwm500.json")); r = json.load(open(RUNS / "iccv_test" / "per_item.json"))["datasets"]["scand"]; ix = Index("scand"); gt = np.stack([ix.local_path(int(i), int(t), 8)[0] for i, t in zip(r["traj"], r["t"])])
    for n in POL:
        p = plans(n, {"scand": ("scand", r["traj"], r["t"])})["scand"]; e = np.sqrt(((p - gt) ** 2).sum(-1).mean(-1)).mean(0) / METRIC_WAYPOINT_SPACING["scand"]; d = np.abs(e - np.array(old["scand"][n]["per_item_legacy"])).max(); print(n, "largest per-item difference to the stored run:", d); assert d < 1e-3


def run():
    Z = {d: np.load(f) for d, f in SRC.items()}; assert not list(OUT.glob("plans_*.npz")), "the test items are run once"
    P = {n: plans(n, {d: (d, z["traj"], z["t"]) for d, z in Z.items()}) for n in POL}
    for d, z in Z.items(): np.savez(OUT / f"plans_{d}.npz", traj=z["traj"], t=z["t"], **{n: P[n][d] for n in POL})


def report():
    from .final_v30 import DEFAULT, MAT, WEIGHTS, speed
    from .fuse import bayes, length
    from .paper_extra import boot
    from .universal import average, plan
    rng = np.random.default_rng(0); err = lambda p, g: np.sqrt(((p - g) ** 2).sum(-1).mean(-1)); R = {}; B = {}; ref = json.load(open(RUNS / "v30_test" / "paper.json")); M = {}
    for ds, f in SRC.items():
        z = np.load(f); q = np.load(OUT / f"plans_{ds}.npz"); gt = z["gt"]; assert (z["traj"] == q["traj"]).all() and (z["t"] == q["t"]).all(); P = {"PolarNWM": list(z["v30"]), **{n: list(q[n]) for n in POL}}
        if ds != "go_stanford":
            import trnwm.final_v30 as F
            u = METRIC_WAYPOINT_SPACING[ds]; pr = np.load(RUNS / "v30_test" / f"prior_{ds}.npz"); W = WEIGHTS[ds]; P["one configuration"] = [plan(average(z, k, z["past"], u), z["past"], z["goal"], u, u) for k in range(3)]; F.WEIGHTS[ds] = (W[0], 0, W[2], W[3]); P["no world model"] = []
            for k in range(3): pm = bayes(pr[f"mu{k}"], pr[f"lg{k}"], np.zeros_like(pr[f"lg{k}"]), 0); L = length(pm) / 8 / u; P["no world model"].append(pm * (np.clip(speed(ds, z["past"], z["goal"], L, None), .03, None) / np.maximum(L, .03))[:, None, None])
            F.WEIGHTS[ds] = W
        E = {n: np.mean([err(p, gt) for p in v], 0) / MAT[ds] for n, v in P.items()}; Lg = length(gt)
        S = {n: np.mean([err(p * (Lg / np.maximum(length(p), .02))[:, None, None], gt) for p in v], 0) / MAT[ds] for n, v in P.items()}
        if ds != "go_stanford":
            for a, b in (("PolarNWM", "full"), ("no world model", "no world model")): assert abs(E[a].mean() - ref[ds]["ate"][b]) < 1e-5, (ds, a)
        turn = np.degrees(np.abs(np.arctan2(gt[:, -1, 1], gt[:, -1, 0]))) > 15; r = {"n": len(gt), "ate": {n: float(e.mean()) for n, e in E.items()}, "ate, true length": {n: float(e.mean()) for n, e in S.items()}, "turning items": {"n": int(turn.sum()), **{n: float(e[turn].mean()) for n, e in E.items()}}, "length / recorded length": {n: float(np.median(np.mean([length(p) for p in v], 0) / np.maximum(Lg, .05))) for n, v in P.items()}}
        for a in ("PolarNWM", "one configuration", "no world model"):
            for b in POL:
                if a not in E: continue
                for tag, X in (("", E), (", true length", S)):
                    d = X[a] - X[b]; k = f"{a} - {b}{tag}"; bs = boot(d, z["traj"], rng); r[k] = [float(d.mean()), *np.percentile(bs, [2.5, 97.5]).tolist()]
                    if ds in DS3: B.setdefault(k, []).append(bs); M.setdefault(k, []).append(d.mean())
        R[ds] = r
    R["mean of 3"] = {"ate": {n: float(np.mean([R[d]["ate"][n] for d in DS3])) for n in R["recon"]["ate"]}, "ate, true length": {n: float(np.mean([R[d]["ate, true length"][n] for d in DS3])) for n in R["recon"]["ate"]}, **{k: [float(np.mean(M[k])), *np.percentile(np.mean(v, 0), [2.5, 97.5]).tolist()] for k, v in B.items()}}
    json.dump(R, open(OUT / "results.json", "w"), indent=1)
    for d, r in R.items(): print(d, *[f"\n   {k}: " + (str({a: round(b, 3) for a, b in v.items()}) if isinstance(v, dict) else str(np.round(v, 3).tolist())) for k, v in r.items()])


if __name__ == "__main__": {"check": check, "run": run, "report": report}[sys.argv[1]]()
