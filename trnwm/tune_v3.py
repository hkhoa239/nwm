"""v3 planner tuning on VALIDATION items only (held-out 10% of hindsight training windows, goal offset 8; never test).

Components: collision term (off / global v2 / per-frame ground), visual speed prior from the context frames
(posterior, lattice scale, length term weight len_w), Expert-1 reliability gate (gate_rel), prior weight beta,
Expert-2 weight lam_2. Coordinate search; criterion fixed before running (2026-12-11): mean over datasets of
ATE(cfg) / ATE(v2 config) on the same items (scale-free, so TartanDrive's metre-scale errors do not dominate).

python -m trnwm.tune_v3 --residual R --prior P --out runs/v3/tune_<tag>.json
"""
import argparse
import json

import numpy as np
import torch

from .config import RUNS, TRAIN_DATASETS
from .data import DSCache
from .eval_offline import load_models
from .planner import plan
from .speed_table import load_speed
from .valset import build_ctx, val_indices

V2 = {"use_prior": True, "beta": 1.0, "use_expert2": True, "use_residual": True, "lam_2": 1.0, "tau": 0.1}
COLL = {"global": {"use_collision": True}, "off": {"use_collision": False},
        "frame": {"use_collision": True, "ground": "frame", "z0": 0.3, "band_slope": 0.04}}


class Bank:
    """Pre-built planner contexts (speed on and off) for each dataset's validation items."""

    def __init__(self, prior, n, dev="cuda", chunk=50):
        self.data = {}
        for ds in TRAIN_DATASETS:
            c = DSCache(ds, in_ram=False)
            z, _, va = val_indices(ds, n)
            vh, vs, vok = load_speed(ds, "train", c.calib)
            sets = {}
            for sp in (False, True):
                lst = []
                for s in range(0, len(va), chunk):
                    idx = va[s:s + chunk]
                    ctx, gt = build_ctx(c, z, idx, dev, speed=(vh[idx], vs[idx], vok[idx]) if sp else None, prior_goal_dim=prior.goal_dim)
                    lst.append((ctx, gt["path"]))
                sets[sp] = lst
            self.data[ds] = sets
            print(f"[bank] {ds}: {len(va)} validation items; visual speed ok {vok[va].mean():.2f}", flush=True)

    def ate(self, cfg, speed, prior, residual):
        out = {}
        for ds, sets in self.data.items():
            e = []
            for ctx, gt in sets[speed]:
                ctx["gen"] = torch.Generator(device=gt.device).manual_seed(0)
                o = plan(ctx, cfg, prior=prior, residual=residual)
                e.append((o["xy"] - gt).norm(dim=-1).pow(2).mean(-1).sqrt().cpu().numpy())
            out[ds] = np.concatenate(e)
        return out


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--residual", required=True); ap.add_argument("--prior", required=True)
    ap.add_argument("--n", type=int, default=400); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    residual, prior = load_models(a.residual, a.prior, "cuda")
    bank = Bank(prior, a.n)
    rec = []
    ref = bank.ate(dict(V2, **COLL["global"]), False, prior, residual)
    refm = {d: float(v.mean()) for d, v in ref.items()}

    def score(name, cfg, speed):
        r = bank.ate(cfg, speed, prior, residual)
        crit = float(np.mean([r[d].mean() / refm[d] for d in r]))
        rec.append({"name": name, "cfg": cfg, "speed": speed, "crit": crit, "ate": {d: float(v.mean()) for d, v in r.items()}})
        print(f"{name:42s} crit {crit:.3f} | " + " ".join(f"{d} {v.mean():.3f}" for d, v in r.items()), flush=True)
        return crit

    print(f"{'v2 config (reference)':42s} crit 1.000 | " + " ".join(f"{d} {v:.3f}" for d, v in refm.items()), flush=True)
    rec.append({"name": "v2_reference", "cfg": dict(V2, **COLL["global"]), "speed": False, "crit": 1.0, "ate": refm})
    # stage 1: collision term
    best_c = min(COLL, key=lambda k: score(f"collision={k}", dict(V2, **COLL[k]), False))
    cfg = dict(V2, **COLL[best_c])
    # stage 2: visual speed prior x length-term weight x beta
    best, best_s = None, float("inf")
    for lw in (0.0, 0.1, 0.3, 1.0):
        for beta in (0.3, 1.0, 3.0):
            cand = dict(cfg, len_w=lw, beta=beta)
            s = score(f"speed len_w={lw} beta={beta}", cand, True)
            if s < best_s:
                best, best_s = cand, s
    s_nospeed = score(f"no speed, beta={best['beta']}", dict(cfg, beta=best["beta"]), False)
    speed = best_s < s_nospeed
    cfg = best if speed else dict(cfg, beta=best["beta"])
    # stage 3: Expert-1 reliability gate
    gates = {None: min(best_s, s_nospeed)}
    for g in (1.0, 0.5, 0.3):
        gates[g] = score(f"gate_rel={g}", dict(cfg, gate_rel=g), speed)
    g_best = min(gates, key=gates.get)
    if g_best is not None:
        cfg = dict(cfg, gate_rel=g_best)
    # stage 4: Expert-2 weight
    l2s = {1.0: gates[g_best]}
    for l2 in (3.0, 10.0, 30.0):
        l2s[l2] = score(f"lam_2={l2}", dict(cfg, lam_2=l2), speed)
    cfg = dict(cfg, lam_2=min(l2s, key=l2s.get))
    # stage 5: re-check the collision setting with everything else fixed
    cols = {}
    for k in COLL:
        cc = {kk: vv for kk, vv in cfg.items() if kk not in ("use_collision", "ground", "z0", "band_slope")}
        cols[k] = score(f"final, collision={k}", dict(cc, **COLL[k]), speed)
    k_best = min(cols, key=cols.get)
    cfg = dict({kk: vv for kk, vv in cfg.items() if kk not in ("use_collision", "ground", "z0", "band_slope")}, **COLL[k_best])
    final = cols[k_best]
    print(f"SELECTED (validation): speed={speed} cfg={json.dumps(cfg)} crit {final:.3f}", flush=True)
    json.dump({"criterion": "mean over datasets of ATE(cfg)/ATE(v2 config), validation items", "n_per_dataset": a.n,
               "reference_ate": refm, "records": rec, "selected": {"cfg": cfg, "speed": speed, "crit": final},
               "residual": a.residual, "prior": a.prior}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
