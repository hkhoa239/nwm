"""NoMaD's released checkpoint on NWM's navigation_eval items (pre-registered in proposal/nomad_nwm100.md).

Inference follows external/visualnav-transformer/deployment/src/navigate.py with ONE goal image: 4 frames t-3..t, 96x96,
goal unmasked, 10 DDPM steps, get_action (unnormalise + cumulative sum). Waypoints are already in dataset step units.

~/venvs/nwm/bin/python -m trnwm.eval_nomad     (PYTHONPATH: repo, external/diffusion_policy, external/visualnav-transformer/train)
"""
import json

import numpy as np
import torch
import yaml
from PIL import Image

from .config import DATA, METRIC_WAYPOINT_SPACING, ROOT, RUNS
from .eval_items import Index, metrics
from .eval_simple import boot_draws, ci
from .latency_policies import VNT, load, transform_images
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

OUT = RUNS / "nwm100_nomad"
DS = ("recon", "scand", "sacson", "tartan")
PUB = {"recon": 1.95, "scand": 2.24, "sacson": 3.73, "tartan": 6.32}      # NWM Tab. 7, row NoMaD
SEEDS, NS = (0, 1, 2), 8


@torch.no_grad()
def sample(m, cfg, sched, ds, items, seed, st, bs=25):
    """(N, NS, 8, 2) waypoints in step units"""
    gen = torch.Generator("cuda").manual_seed(seed); out = []
    size = tuple(cfg["image_size"]); im = lambda n, t: Image.open(DATA / ds / n / f"{t}.jpg").convert("RGB")
    for a in range(0, len(items), bs):
        b = items[a:a + bs]
        obs = torch.cat([transform_images([im(n, s) for s in range(t - cfg["context_size"], t + 1)], size) for n, t in b]).cuda()
        goal = torch.cat([transform_images([im(n, t + 8)], size) for n, t in b]).cuda()
        cond = m("vision_encoder", obs_img=obs, goal_img=goal, input_goal_mask=torch.zeros(len(b)).long().cuda())
        cond = cond.repeat_interleave(NS, 0)
        x = torch.randn((len(cond), cfg["len_traj_pred"], 2), device="cuda", generator=gen)
        sched.set_timesteps(cfg["num_diffusion_iters"])
        for k in sched.timesteps:
            x = sched.step(m("noise_pred_net", sample=x, timestep=k, global_cond=cond), k, x, generator=gen).prev_sample
        d = (x + 1) / 2 * (st[1] - st[0]) + st[0]
        out.append(d.cumsum(1).view(len(b), NS, -1, 2).cpu().numpy())
    return np.concatenate(out)


def main():
    assert not (OUT / "results.json").exists(), "this evaluation is run once"
    m, cfg, miss = load("nomad"); print("missing/unexpected keys:", miss.missing_keys, miss.unexpected_keys)
    assert not miss.missing_keys and not miss.unexpected_keys
    s = yaml.safe_load(open(f"{VNT}/train/vint_train/data/data_config.yaml"))["action_stats"]
    st = torch.tensor([s["min"], s["max"]], dtype=torch.float32, device="cuda")
    sched = DDPMScheduler(num_train_timesteps=cfg["num_diffusion_iters"], beta_schedule="squaredcos_cap_v2", clip_sample=True, prediction_type="epsilon")
    s32 = json.load(open(RUNS / "nwm100_s32" / "per_item.json"))["datasets"]; out = {}
    for ds in DS:
        ix = Index(ds); r = s32[ds]; names = ix.idx["names"]; items = [(str(names[i]), int(t)) for i, t in zip(r["traj"], r["t"])]
        z = {"traj": r["traj"], "t": r["t"]}; sp = METRIC_WAYPOINT_SPACING[ds]; per = []
        for sd in SEEDS:
            P = sample(m, cfg, sched, ds, items, sd, st) * sp                      # metres
            assert P.shape == (len(items), NS, 8, 2)
            per.append(np.stack([metrics(ds, ix, z, P[:, k], np.zeros(len(items)))[:, 0] for k in range(NS)], 1))
        per = np.stack(per)                                                          # (seed, item, sample) ATE, NWM units
        first = per[:, :, 0].mean(0); d = np.array(r["legacy_ate"]["S-32"]) - first
        lo, hi = ci(boot_draws(d, r["traj"]))
        out[ds] = {"n": len(items), "nomad_ate": float(first.mean()), "nomad_ate_per_seed": per[:, :, 0].mean(1).tolist(),
                   "nomad_ate_all_samples": float(per.mean()), "nomad_best_of_8": float(per.min(2).mean()), "published_nomad": PUB[ds],
                   "s32_ate": float(np.mean(r["legacy_ate"]["S-32"])), "s32_minus_nomad": [float(d.mean()), lo, hi],
                   "traj": r["traj"], "t": r["t"], "per_item": first.tolist()}
        print(ds, {k: v for k, v in out[ds].items() if k not in ("traj", "t", "per_item")}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True); json.dump(out, open(OUT / "results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
