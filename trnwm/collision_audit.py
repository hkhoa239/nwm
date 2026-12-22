"""Obstacle-term sanity check that needs no test data: a path the robot actually drove is collision-free by definition,
so the fraction of ground-truth future paths that the occupancy grid flags (soft cost, hard rejection) is a false-positive
rate of the collision term. Uses frames of training trajectories (the collision term has no trained parameters), never
NWM test items. Occupied-cell density ahead is reported as an anti-vacuity check (a term that flags nothing has 0% FP).

python -m trnwm.collision_audit [ds ...]                    current planner default (global ground, z0=0.2)
python -m trnwm.collision_audit --sweep                     I0 sweep; selection rule fixed in advance (see main)
TRNWM_CACHE=.../cache_v1 python -m trnwm.collision_audit    v1
"""
import argparse
import json
import os

import numpy as np
import torch

from . import geometry as G
from .config import CACHE, EVAL_DATASETS
from .data import DSCache, goal_items
from .planner import collision_cost, occupancy_grid

OUT = (os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/runs/v2")


@torch.no_grad()
def audit(ds, n=1000, dev="cuda", hard=0.5, ground="global", z0=0.2, band_slope=0.0, verbose=True):
    c = DSCache(ds, in_ram=False)
    rows, paths, goals = goal_items(c, goal_offsets=(8,))
    sel = np.random.default_rng(1).choice(len(rows), min(n, len(rows)), replace=False)
    rows, paths = rows[sel], paths[sel]
    out = {"cc_mean": [], "hard": [], "ground_frac": [], "density": []}
    for s in range(0, len(rows), 100):
        r = rows[s:s + 100, 0]; B = len(r)
        d = torch.stack([c.frame(int(x))[1] for x in r]).to(dev)
        cal = (c.K[None].expand(B, -1).to(dev), torch.full((B,), c.h * c.depth_scale, device=dev), torch.full((B,), c.pitch, device=dev))
        pts, val = G.lift(d, *cal)
        pts, val = pts.reshape(B, -1, 3), val.reshape(B, -1)
        occ, meta = occupancy_grid(pts, val, zband=(z0, 1.6), ground=ground, band_slope=band_slope)
        cc = collision_cost(occ, meta, torch.as_tensor(paths[s:s + 100], device=dev)[:, None])[:, 0]
        out["cc_mean"].append(cc.cpu().numpy()); out["hard"].append((cc > hard).float().cpu().numpy())
        z = pts[..., 2]; ahead = val & (pts[..., 0] > 0.5) & (pts[..., 0] < 3.0) & (pts[..., 1].abs() < 0.5)
        out["ground_frac"].append(((z.abs() < 0.15) & ahead).float().sum(1).div(ahead.float().sum(1).clamp(min=1)).cpu().numpy())
        (xr, yr, res) = meta
        ix0, ix1 = int((0.5 - xr[0]) / res), int((6.0 - xr[0]) / res)
        iy0, iy1 = int((-3.0 - yr[0]) / res), int((3.0 - yr[0]) / res)
        out["density"].append(occ[:, ix0:ix1, iy0:iy1].mean((1, 2)).cpu().numpy())
    res = {"n": int(len(rows)), "ground": ground, "z0": z0, "band_slope": band_slope,
           "gt_path_cost_mean": float(np.concatenate(out["cc_mean"]).mean()),
           "gt_path_hard_rejected": float(np.concatenate(out["hard"]).mean()),
           "near_ground_points_ahead_within_15cm": float(np.concatenate(out["ground_frac"]).mean()),
           "occupied_density_ahead": float(np.concatenate(out["density"]).mean()),
           "h_times_s": c.h * c.depth_scale, "pitch_deg": float(np.degrees(c.pitch)), "fov_x_deg": c.calib.get("fov_x_deg")}
    if verbose:
        print(f"{ds:7s} [{ground}, z0={z0}, slope={band_slope}] GT paths: mean cost {res['gt_path_cost_mean']:.3f}, "
              f"hard-rejected {100 * res['gt_path_hard_rejected']:.1f}% | occupied density 0.5-6 m ahead {100 * res['occupied_density_ahead']:.1f}% | "
              f"h·s {res['h_times_s']:.2f} m, pitch {res['pitch_deg']:+.1f}°", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", nargs="*", default=EVAL_DATASETS)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    tag = "v1" if "cache_v1" in str(CACHE) else "v2"
    if not a.sweep:
        res = {ds: audit(ds) for ds in a.ds}
        json.dump(res, open(os.path.join(OUT, f"collision_audit_{tag}.json"), "w"), indent=1)
        return
    # I0 sweep. Selection rule (fixed before running, proposal/next_hypotheses.md §6): hard-rejection of driven paths
    # <= 4% on EVERY dataset; among those, the largest minimum (over datasets) occupied density ahead.
    grid = [("global", 0.2, 0.0)] + [("frame", z0, sl) for z0 in (0.15, 0.2, 0.3) for sl in (0.0, 0.02, 0.04)]
    allres = []
    for g, z0, sl in grid:
        r = {ds: audit(ds, ground=g, z0=z0, band_slope=sl, verbose=False) for ds in a.ds}
        fp = max(v["gt_path_hard_rejected"] for v in r.values()); dens = min(v["occupied_density_ahead"] for v in r.values())
        print(f"[{g:6s} z0={z0:.2f} slope={sl:.2f}] max FP {100 * fp:5.1f}% | min density {100 * dens:5.1f}% | "
              + " ".join(f"{ds} {100 * v['gt_path_hard_rejected']:.1f}%/{100 * v['occupied_density_ahead']:.1f}%" for ds, v in r.items()), flush=True)
        allres.append({"ground": g, "z0": z0, "band_slope": sl, "max_fp": fp, "min_density": dens, "per_dataset": r})
    ok = [x for x in allres if x["max_fp"] <= 0.04]
    sel = max(ok, key=lambda x: x["min_density"]) if ok else None
    print("SELECTED:", None if sel is None else {k: sel[k] for k in ("ground", "z0", "band_slope", "max_fp", "min_density")})
    json.dump({"rule": "max_fp<=0.04 on every dataset; maximise min occupied density ahead", "grid": allres,
               "selected": None if sel is None else {k: sel[k] for k in ("ground", "z0", "band_slope")}},
              open(os.path.join(OUT, f"collision_sweep_{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
