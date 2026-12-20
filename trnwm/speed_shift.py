"""Post-hoc diagnosis of the v3 SCAND regression (EXPLORATORY: prompted by development-set results).

(1) Speed of NWM's predefined 100-item test sets vs all 8-step windows of the training and test trajectories.
(2) Quality of the visual speed estimate (trnwm.speed_table) against odometry speed over the same context window.
Writes runs/v3/speed_shift.json.

python -m trnwm.speed_shift
"""
import json

import numpy as np

from .config import CACHE, RUNS
from .data import DSCache
from .prepare import load_index
from .speed_table import visual_speed


def main():
    out = {}
    for ds in ["recon", "scand", "sacson", "tartan"]:
        idx = load_index(ds); P, off, sp = idx["positions"], idx["offsets"], idx["split"]

        def spd(split):
            v = []
            for i in np.where(sp == split)[0]:
                p = P[off[i]:off[i + 1]]
                if len(p) > 9:
                    v.append(np.linalg.norm(p[8:] - p[:-8], axis=1) / 8)
            return np.concatenate(v)

        tr, te = spd(0), spd(1)
        c = DSCache(ds, in_ram=False)
        ze = np.load(CACHE / ds / "e1_eval.npz")
        it = np.array([np.linalg.norm(c.pose(int(i), int(t) + 8)[0] - c.pose(int(i), int(t))[0]) / 8 for i, t, _ in ze["items"]])
        z = np.load(CACHE / ds / "e1_train.npz"); ra = np.load(CACHE / ds / "rows.npz")["rows"]
        v, ok = visual_speed(np.load(CACHE / ds / "speed_train.npz")["est"], c.depth_scale)
        past = np.full(len(v), np.nan)
        for k, r in enumerate(z["rows"][:, 0]):
            i, t = ra[r]
            if t >= 3:
                past[k] = sum(np.linalg.norm(c.pose(i, s + 1)[0] - c.pose(i, s)[0]) for s in range(t - 3, t)) / 3
        m = ok & np.isfinite(past)
        cal = c.calib.get("vo_speed", {})
        out[ds] = {"speed_train_traj": [float(tr.mean()), float(np.median(tr))], "speed_test_traj": [float(te.mean()), float(np.median(te))],
                   "speed_nwm_items": [float(it.mean()), float(np.median(it))],
                   "frac_items_below_half_train_median": float(np.mean(it < 0.5 * np.median(tr))),
                   "frac_items_above_1.5x_train_median": float(np.mean(it > 1.5 * np.median(tr))),
                   "visual_vs_odometry_past_speed_corr": float(np.corrcoef(v[m], past[m])[0, 1]), "visual_ok_rate": float(ok.mean()),
                   "calib_sigma_used_mad": cal.get("sigma"), "plain_std_of_future_speed": cal.get("sigma_prior_only"),
                   "nwm_cem_prior_speed_m_per_step": None}
        print(ds, json.dumps({k: (np.round(v_, 3).tolist() if isinstance(v_, list) else (round(v_, 3) if isinstance(v_, float) else v_)) for k, v_ in out[ds].items()}), flush=True)
    # NWM's hand-set CEM prior speed (from the v1/v2 eval diagnostics)
    ev = json.load(open(RUNS / "v2" / "eval_offline_strict.json"))["results"]
    for ds in out:
        out[ds]["nwm_cem_prior_speed_m_per_step"] = ev[ds]["diag"]["cem_prior_speed_m_per_step"]
    json.dump(out, open(RUNS / "v3" / "speed_shift.json", "w"), indent=1)


if __name__ == "__main__":
    main()
