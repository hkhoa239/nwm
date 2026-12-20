"""R2 (training seeds) and the ablation table, on the frozen MatNWM-protocol items.

Pre-registered in proposal/solutions_v4.md ("R2 and ablation table"). Hyperparameters are frozen from
runs/v3/tune_speedprior.json (v3) and runs/v5/tune_critic.json (critics); nothing is tuned on these items.

For one training seed s, every variant is run with evaluation seeds 0, 1, 2 and saved, resumably, as
  <out>/t<s>/<ds>/<variant>.npz   (metrics (S,N,5): legacy ATE, RPE, metric ATE m, FDE m, heading deg; xy (S,N,8,2); yaw (S,N))
plus, once per dataset, <out>/items_<ds>.npz (trajectory ids, ground-truth paths, straight-line metrics).

python -m trnwm.eval_r2 --tseed 0 --out runs/v9/eval                 # v3 + ablations A0-A10
python -m trnwm.eval_r2 --tseed 1 --out runs/v9/eval --critics       # critics R and N (R2-c)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from .config import RUNS
from .critic import load_critic
from .eval_items import Index, metrics, run_cfg
from .eval_offline import load_models
from .prepare import load_calib
from .speed_table import speed_estimate

V9 = RUNS / "v9"
DS = ("recon", "sacson", "scand", "tartan", "go_stanford")


def ckpts(s):
    """Checkpoints of training seed s. Seed 0 = the existing v3 / M-B models; seeds 1, 2 = runs/v9/train."""
    T = V9 / "train"
    if s == 0:
        return {"residual": RUNS / "v2" / "residual" / "residual.pt", "prior": RUNS / "v3" / "prior_speed" / "prior.pt",
                "prior_nospeed": T / "prior_nospeed_s0" / "prior.pt",
                "critic_R": RUNS / "v5" / "critic_render" / "critic.pt", "critic_N": RUNS / "v5" / "critic_norender" / "critic.pt"}
    return {"residual": T / f"residual_s{s}" / "residual.pt", "prior": T / f"prior_speed_s{s}" / "prior.pt",
            "prior_nospeed": T / f"prior_nospeed_s{s}" / "prior.pt",
            "critic_R": T / f"critic_render_s{s}" / "critic.pt", "critic_N": T / f"critic_norender_s{s}" / "critic.pt"}


def variants(base, lam):
    """name -> (planner cfg, prior key, per-item visual speed on?, critic key). Each ablation changes one thing."""
    abl = {
        "A0_full": (base, "prior", True, None),
        "A1_no_prior": (dict(base, use_prior=False), "prior", True, None),
        "A2_beta0": (dict(base, beta=0.0), "prior", True, None),
        "A3_prior_top": ("prior_top", "prior", True, None),
        "A4_no_visual_speed": (base, "prior", False, None),
        "A5_prior_no_speed": (base, "prior_nospeed", True, None),
        "A6_no_expert2": (dict(base, use_expert2=False), "prior", True, None),
        "A7_e2_transport_only": (dict(base, use_residual=False), "prior", True, None),
        "A8_no_expert1": (dict(base, gate_rel=0.0), "prior", True, None),
        "A9_no_gate": ({k: v for k, v in base.items() if k != "gate_rel"}, "prior", True, None),
        "A10_collision_on": (dict(base, use_collision=True), "prior", True, None),
    }
    crit = {
        "C_R_render": (dict(base, use_expert2=False, use_critic=True, lam_c=lam["render"]), "prior", True, "critic_R"),
        "C_N_norender": (dict(base, use_expert2=False, use_critic=True, lam_c=lam["norender"]), "prior", True, "critic_N"),
    }
    return abl, crit


def save_items(out, ds, z, ix, v_fit):
    f = out / f"items_{ds}.npz"
    if f.exists():
        return
    N = len(z["t"])
    gt = [ix.local_path(int(z["traj"][k]), int(z["t"][k]), 8) for k in range(N)]
    straight = np.tile(np.stack([np.arange(1, 9) * v_fit, np.zeros(8)], 1)[None], (N, 1, 1))
    np.savez(f, traj=np.asarray(z["traj"]), t=np.asarray(z["t"]), gt_xy=np.stack([g[0] for g in gt]),
             gt_yaw=np.array([g[1] for g in gt]), straight=metrics(ds, ix, z, straight, np.zeros(N)), v_fit=v_fit,
             items_sha256=str(z["items_sha256"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tseed", type=int, required=True)
    ap.add_argument("--out", default=str(V9 / "eval"))
    ap.add_argument("--ds", nargs="+", default=list(DS))
    ap.add_argument("--cache", default=str(RUNS / "v4" / "itemcache_matnwm500"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--critics", action="store_true", help="run the critic variants (R2-c) instead of A0-A10")
    ap.add_argument("--only", nargs="+", default=None, help="subset of variant names")
    ap.add_argument("--n", type=int, default=0, help="first n items only (smoke test on development items)")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tb = json.load(open(RUNS / "v3" / "tune_speedprior.json")); base = tb["selected"]["cfg"]
    tc = json.load(open(RUNS / "v5" / "tune_critic.json"))
    lam = {m: tc["selected"][m]["lam_c"] for m in ("render", "norender")}
    abl, crit = variants(base, lam)
    todo = crit if a.critics else abl
    if a.only:
        todo = {k: v for k, v in todo.items() if k in a.only}
    C = ckpts(a.tseed)
    need = {"residual", "prior"} | {v[1] for v in todo.values()} | {v[3] for v in todo.values() if v[3]}
    missing = [k for k in sorted(need) if not Path(C[k]).exists()]
    if missing:
        raise SystemExit(f"[eval_r2] training seed {a.tseed}: missing checkpoints {[str(C[k]) for k in missing]}")
    residual, prior = load_models(str(C["residual"]), str(C["prior"]), "cuda")
    priors = {"prior": prior}
    if "prior_nospeed" in need:
        priors["prior_nospeed"] = load_models(None, str(C["prior_nospeed"]), "cuda")[1]
    critics = {k: load_critic(str(C[k])) for k in need if k.startswith("critic_")}
    json.dump({"tseed": a.tseed, "ckpts": {k: str(v) for k, v in C.items()}, "base_cfg": base, "lam_c": lam,
               "variants": {k: [v[0], v[1], v[2], v[3]] for k, v in todo.items()}, "eval_seeds": a.seeds},
              open(out / f"t{a.tseed}{'_critics' if a.critics else ''}_manifest.json", "w"), indent=1)
    for ds in a.ds:
        try:
            z = dict(np.load(Path(a.cache) / f"{ds}.npz"))
            if a.n:
                N0 = len(z["t"])
                z = {k: (v[: a.n] if v.ndim and len(v) == N0 else v) for k, v in z.items()}
            calib = load_calib(ds); ix = Index(ds); v_fit = ix.train_fit_speed()
            key = "vo_speed_v3" if "vo_speed_v3" in calib else "vo_speed"
            sp = speed_estimate(z["speed_est"], calib, key)
            save_items(out, ds, z, ix, v_fit)
            d = out / f"t{a.tseed}" / ds; d.mkdir(parents=True, exist_ok=True)
            for name, (cfg, pk, use_sp, ck) in todo.items():
                f = d / f"{name}.npz"
                if f.exists():
                    continue
                t0 = time.time()
                seeds = a.seeds[:1] if cfg == "prior_top" else a.seeds          # the prior's top component is deterministic
                M, XY, YW = [], [], []
                for sd in seeds:
                    xy, yw, _ = run_cfg(ds, z, calib, residual, priors[pk], cfg, sp if use_sp else None, v_fit, seed=sd,
                                        critic=critics.get(ck) if ck else None)
                    M.append(metrics(ds, ix, z, xy, yw)); XY.append(xy); YW.append(yw)
                np.savez(f, metrics=np.stack(M), xy=np.stack(XY).astype(np.float32), yaw=np.stack(YW).astype(np.float32),
                         seeds=np.array(seeds), seconds=time.time() - t0)
                m = np.stack(M)[:, :, 0].mean(1)
                print(f"[t{a.tseed} {ds}] {name:22s} legacy ATE {m.mean():.3f} (per eval seed {np.round(m, 3).tolist()}) "
                      f"{time.time() - t0:.0f}s", flush=True)
        except Exception as e:                       # one dataset failing must not lose the others
            print(f"[eval_r2] t{a.tseed} {ds} FAILED: {type(e).__name__}: {e}", flush=True)
            continue


if __name__ == "__main__":
    main()
