"""GNM, ViNT and NoMaD (released checkpoints) on the frozen 500-item draw and on NWM's items (proposal/policies_500.md).

NoMaD uses trnwm.eval_nomad.sample unchanged (first of 8 samples, seeds 0-2). GNM and ViNT are deterministic, take frames
t-5..t (frame 0 is repeated when t < 5) and predict 5 waypoints in step units; waypoints 6-8 repeat the last predicted step.

~/venvs/nwm/bin/python -m trnwm.eval_policies {nwm100|matnwm500}      (same PYTHONPATH as eval_nomad)
"""
import json
import sys

import numpy as np
import torch
import yaml
from PIL import Image

from .config import DATA, METRIC_WAYPOINT_SPACING, RUNS
from .eval_items import Index, metrics
from .eval_nomad import NS, SEEDS, sample
from .eval_simple import boot_draws, ci
from .latency_policies import VNT, load, transform_images
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

OUT = RUNS / "policies"
S32 = {"matnwm500": RUNS / "iccv_test" / "per_item.json", "nwm100": RUNS / "nwm100_s32" / "per_item.json"}
MAT_SP = {"recon": 0.25, "sacson": 0.255, "scand": 0.36, "tartan": 0.72, "go_stanford": 0.12}


@torch.no_grad()
def regress(m, cfg, ds, items, bs=25):
    """(N, 8, 2) waypoints in step units"""
    size = tuple(cfg["image_size"]); im = lambda n, t: Image.open(DATA / ds / n / f"{t}.jpg").convert("RGB"); out = []
    for a in range(0, len(items), bs):
        b = items[a:a + bs]
        obs = torch.cat([transform_images([im(n, max(s, 0)) for s in range(t - cfg["context_size"], t + 1)], size) for n, t in b]).cuda()
        goal = torch.cat([transform_images([im(n, t + 8)], size) for n, t in b]).cuda()
        w = m(obs, goal)[1][..., :2].float().cpu().numpy(); assert w.shape == (len(b), 5, 2)
        step = w[:, -1] - w[:, -2]
        out.append(np.concatenate([w, w[:, -1:] + step[:, None] * np.arange(1, 4)[None, :, None]], 1))
    return np.concatenate(out)


def main(which):
    f = OUT / f"{which}.json"; assert not f.exists(), "this evaluation is run once"
    s32 = json.load(open(S32[which]))["datasets"]
    s = yaml.safe_load(open(f"{VNT}/train/vint_train/data/data_config.yaml"))["action_stats"]
    st = torch.tensor([s["min"], s["max"]], dtype=torch.float32, device="cuda"); out = {}
    for name in ("gnm", "vint", "nomad"):
        m, cfg, miss = load(name); assert not miss.missing_keys and not miss.unexpected_keys, (name, miss)
        sched = DDPMScheduler(num_train_timesteps=10, beta_schedule="squaredcos_cap_v2", clip_sample=True, prediction_type="epsilon")
        for ds, r in s32.items():
            ix = Index(ds); nm = ix.idx["names"]; items = [(str(nm[i]), int(t)) for i, t in zip(r["traj"], r["t"])]
            z = {"traj": r["traj"], "t": r["t"]}; sp = METRIC_WAYPOINT_SPACING[ds]; zero = np.zeros(len(items))
            if name == "nomad":
                per = np.stack([metrics(ds, ix, z, sample(m, cfg, sched, ds, items, sd, st)[:, 0] * sp, zero)[:, 0] for sd in SEEDS])
            else:
                per = metrics(ds, ix, z, regress(m, cfg, ds, items) * sp, zero)[None, :, 0]
            e = per.mean(0); d = np.array(r["legacy_ate"]["S-32"]) - e; lo, hi = ci(boot_draws(d, r["traj"])); u = sp / MAT_SP[ds]
            o = out.setdefault(ds, {"n": len(items), "s32_ate_mat": float(np.mean(r["legacy_ate"]["S-32"]) * u)})
            o[name] = {"ate_legacy": float(e.mean()), "ate_mat": float(e.mean() * u), "ate_mat_per_seed": (per.mean(1) * u).tolist(),
                       "s32_minus_this_mat": [float(d.mean() * u), lo * u, hi * u], "per_item_legacy": e.tolist()}
            print(which, ds, name, {k: v for k, v in o[name].items() if k != "per_item_legacy"}, "S-32", round(o["s32_ate_mat"], 3), flush=True)
        del m; torch.cuda.empty_cache()
    OUT.mkdir(parents=True, exist_ok=True); json.dump(out, open(f, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
