"""H2 re-test after the camera-model correction (read-only: changes no calibration).

(1) FOV sweep on rotation-dominant TRAINING pairs: does transport beat 'copy the source cell', and is the best FOV
    near the calibrated one?  (2) Held-out TEST pairs: co-visible transport vs copy (static ego-pixels excluded),
    compared with the first run (runs/diag_residual.json, pinhole everywhere).

python -m trnwm.h2_test
"""
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from . import geometry as G
from .config import GRID_H, GRID_W, RUNS, TRAIN_DATASETS
from .data import DSCache, train_pairs


def _load(c, rows, dev):
    return torch.from_numpy(np.stack([np.asarray(c.feats[int(r)], np.float32) for r in rows])).to(dev)


def _depth(c, rows, dev):
    return torch.from_numpy(np.stack([np.asarray(c.depth[int(r)], np.float32) for r in rows])).to(dev) * c.depth_scale


def _gain(c, P, K, dev):
    B = len(P)
    fs, ft, dsrc = _load(c, P[:, 0], dev), _load(c, P[:, 1], dev), _depth(c, P[:, 0], dev)
    dxi = torch.tensor(P[:, 2:5], dtype=torch.float32, device=dev)
    h = torch.full((B,), c.h * c.depth_scale, device=dev); p = torch.full((B,), c.pitch, device=dev)
    Kt = torch.tensor(K, device=dev)[None].expand(B, -1)
    Ft, M, _ = G.transport(fs, dsrc, Kt, h, p, dxi, Kt, h, p, (GRID_H, GRID_W))
    ok = (~c.static12).to(dev)[None].expand_as(M)
    cov = (M > 0.5) & ok
    dt = (1 - F.cosine_similarity(Ft, ft, dim=1))[cov].mean().item()
    dc = (1 - F.cosine_similarity(fs, ft, dim=1))[cov].mean().item()
    return dt, dc


@torch.no_grad()
def main(datasets=TRAIN_DATASETS, dev="cuda"):
    v1 = json.load(open(RUNS / "diag_residual.json"))
    v1 = v1[[k for k in v1 if "residual_soft" not in k][0]]
    out = {}
    for ds in datasets:
        c = DSCache(ds, in_ram=False)
        K0 = c.calib["K_norm"]; aspect = K0[1] / K0[0]
        fov0 = c.calib["fov_x_deg"]
        # (1) FOV sweep on rotation-dominant training pairs
        P = train_pairs(c, offsets=(2, 4, 8))
        t = np.hypot(P[:, 2], P[:, 3]); yaw = np.abs(P[:, 4])
        sel = (yaw > np.radians(10)) & (yaw < np.radians(35)) & (t < 1.0)
        if sel.sum() < 100:
            sel = (yaw > np.radians(10)) & (yaw < np.radians(35)) & (t < 2.0)
        R = P[sel][np.random.default_rng(0).choice(sel.sum(), min(400, sel.sum()), replace=False)]
        sweep = []
        for fov in sorted(set([int(round(fov0))] + list(range(30, 125, 10)))):
            fx = 0.5 / math.tan(math.radians(fov) / 2)
            dt, dc = _gain(c, R, [fx, fx * aspect, 0.5, 0.5], dev)
            sweep.append((fov, round(dt - dc, 4)))
        best = min(sweep, key=lambda x: x[1])
        # (2) held-out test pairs at the calibrated intrinsics
        T = []
        for i in np.where(c.idx["split"] == 1)[0]:
            L = c.traj_len(i)
            for tt in range(0, L - 16, 4):
                for k in (2, 4, 8, 16):
                    if c.row(i, tt) >= 0 and c.row(i, tt + k) >= 0:
                        T.append((c.row(i, tt), c.row(i, tt + k), *c.rel_pose(i, tt, tt + k)))
        T = np.array(T)
        T = T[np.random.default_rng(0).choice(len(T), min(4096, len(T)), replace=False)]
        res = [_gain(c, T[s:s + 256], K0, dev) for s in range(0, len(T), 256)]
        dt = float(np.mean([r[0] for r in res])); dc = float(np.mean([r[1] for r in res]))
        out[ds] = {"calibrated_fov": fov0, "sweep_transport_minus_copy": sweep, "sweep_best_fov": best[0],
                   "test_covisible_transport": dt, "test_covisible_copy": dc,
                   "v1_covisible_transport": v1[ds]["cov_tr"], "v1_covisible_copy": v1[ds]["cov_copy"]}
        verdict = "TRANSPORT BEATS COPY" if dt < dc else "copy still better"
        print(f"{ds:7s} FOV {fov0:.0f} (sweep best {best[0]}, gain at calibrated {dict(sweep)[int(round(fov0))]:+.3f}) | test co-visible: "
              f"transport {dt:.3f} vs copy {dc:.3f} -> {verdict} | first run: transport {v1[ds]['cov_tr']:.3f} vs copy {v1[ds]['cov_copy']:.3f}", flush=True)
    prev = json.load(open(RUNS / "h2_test.json")) if (RUNS / "h2_test.json").exists() else {}
    prev.update(out)
    json.dump(prev, open(RUNS / "h2_test.json", "w"), indent=1)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:] or TRAIN_DATASETS)
