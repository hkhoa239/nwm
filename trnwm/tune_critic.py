"""Choose the critic weight lam_c per variant on VALIDATION items only (held-out hindsight windows, horizon 8).
Base = v3 as selected (runs/v3/tune_speedprior.json, speed features from the v3 calibration), Expert 2 replaced by the
critic. Criterion: mean over datasets of ATE(cfg) / ATE(v3 as selected) on the same items.

python -m trnwm.tune_critic --critics runs/v5/critic_render/critic.pt ... --out runs/v5/tune_critic.json
"""
import argparse
import json

import numpy as np
import torch

from .config import RUNS, TRAIN_DATASETS
from .critic import load_critic
from .data import DSCache
from .eval_offline import load_models
from .planner import plan
from .speed_table import load_speed
from .valset import build_ctx, val_indices

LAMS = (0.3, 1.0, 3.0, 10.0)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--critics", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t = json.load(open(RUNS / "v3" / "tune_speedprior.json"))
    residual, prior = load_models(t["residual"], t["prior"], "cuda")
    base = t["selected"]["cfg"]
    bank = {}
    for ds in TRAIN_DATASETS:
        c = DSCache(ds, in_ram=False); z, _, va = val_indices(ds, a.n)
        vh, vs, vok = load_speed(ds, "train", c.calib, key="vo_speed_v3")
        bank[ds] = [build_ctx(c, z, va[s:s + 50], "cuda", speed=(vh[va[s:s + 50]], vs[va[s:s + 50]], vok[va[s:s + 50]]), prior_goal_dim=prior.goal_dim)
                    for s in range(0, len(va), 50)]

    def ate(cfg, critic=None):
        r = {}
        for ds, lst in bank.items():
            e = []
            for ctx, gt in lst:
                ctx["gen"] = torch.Generator(device="cuda").manual_seed(0)
                o = plan(ctx, cfg, prior=prior, residual=residual, critic=critic)
                e.append((o["xy"] - gt["path"]).norm(dim=-1).pow(2).mean(-1).sqrt().cpu().numpy())
            r[ds] = float(np.concatenate(e).mean())
        return r

    ref = ate(base)
    print("v3 as selected (Expert 2):", {d: round(v, 3) for d, v in ref.items()}, flush=True)
    out = {"reference_v3": ref, "records": [], "selected": {}}
    for path in a.critics:
        cr = load_critic(path)
        best = None
        for lam in LAMS:
            cfg = dict(base, use_expert2=False, use_critic=True, lam_c=lam)
            r = ate(cfg, cr)
            crit = float(np.mean([r[d] / ref[d] for d in r]))
            out["records"].append({"critic": path, "mode": cr.mode, "lam_c": lam, "crit": crit, "ate": r})
            print(f"[{cr.mode:9s}] lam_c={lam:<4} crit {crit:.3f} | " + " ".join(f"{d} {v:.3f}" for d, v in r.items()), flush=True)
            if best is None or crit < best[1]:
                best = (lam, crit)
        out["selected"][cr.mode] = {"critic": path, "lam_c": best[0], "crit": best[1]}
        print(f"SELECTED {cr.mode}: lam_c={best[0]} crit {best[1]:.3f}", flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
