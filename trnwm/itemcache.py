"""Features, depth, Expert-1 and visual-speed estimates for the frozen S5 items (runs/v4/items/), computed with exactly the
same front end as the training caches (prepare.build_cache, goal_table, speed_table). Writes runs/v4/itemcache/<ds>.npz.

python -m trnwm.itemcache recon scand sacson tartan go_stanford
"""
import json
import multiprocessing as mp
import sys

import numpy as np
import torch
from PIL import Image

from .camera import rectifier, static_mask
from .config import CACHE, DATA, DEPTH_H, DEPTH_W, RUNS
from .prepare import load_calib, load_index

OUT = RUNS / "v4" / "itemcache"


def _frames(ds, names_t, batch=32):
    from .frontend import Frontend
    fe = Frontend("cuda")
    p = np.load(CACHE / "pca.npz"); fe.set_pca(p["mean"], p["comp"])
    calib = load_calib(ds); rect = rectifier(ds); s48 = static_mask(ds, (DEPTH_H, DEPTH_W))
    feats, depth = [], []
    for k in range(0, len(names_t), batch):
        ims = []
        for n, t in names_t[k:k + batch]:
            im = np.array(Image.open(DATA / ds / n / f"{t}.jpg").convert("RGB"))
            ims.append(rect(im) if rect is not None else im)
        x = torch.from_numpy(np.ascontiguousarray(np.stack(ims))).permute(0, 3, 1, 2)
        with torch.no_grad():
            feats.append(fe.project(fe.dino_tokens(x)).cpu().numpy())
            dg = fe.depth_grid(x, calib["fov_x_deg"]).cpu().numpy()
        dg[:, s48] = 0
        depth.append(dg)
    return np.concatenate(feats), np.concatenate(depth)


def build(ds, procs=12, items_dir=RUNS / "v4" / "items", out_dir=OUT):
    from .goal_table import _init, _work
    rec = json.load(open(items_dir / f"{ds}.json"))
    items = rec["items"]
    idx = load_index(ds); name2i = {str(n): j for j, n in enumerate(idx["names"])}
    cur = [(n, t) for n, t in items]; goal = [(n, t + 8) for n, t in items]
    fc, dc = _frames(ds, cur); fg, dg = _frames(ds, goal)
    calib = load_calib(ds)
    ti = np.array([name2i[n] for n, _ in items])
    e1_args = [(int(ti[k]), int(t), int(t + 8), dc[k].astype(np.float32)) for k, (n, t) in enumerate(items)]
    sp_args = [(int(ti[k]), int(t), int(t - 3), dc[k].astype(np.float32)) for k, (n, t) in enumerate(items)]
    with mp.get_context("spawn").Pool(procs, initializer=_init, initargs=(ds, list(idx["names"]), calib["K_norm"], float(calib["height_m"]), float(calib["pitch_rad"]))) as p:
        e1 = np.array(p.map(_work, e1_args, chunksize=4), dtype=np.float64)
        sp = np.array(p.map(_work, sp_args, chunksize=4), dtype=np.float64)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / f"{ds}.npz", names=np.array([n for n, _ in items]), t=np.array([t for _, t in items]), traj=ti,
             feats_c=fc, feats_g=fg, depth_c=dc, depth_g=dg, e1_est=e1, speed_est=sp, items_sha256=rec["items_sha256"])
    print(f"[itemcache] {ds}: {len(items)} items; Expert-1 ok {(e1[:, 0] > 0).mean():.2f}; visual speed ok {(sp[:, 0] > 0).mean():.2f}", flush=True)


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("ds", nargs="+")
    ap.add_argument("--items-dir", default=str(RUNS / "v4" / "items"))
    ap.add_argument("--out-dir", default=str(OUT))
    a = ap.parse_args()
    for ds in a.ds:
        build(ds, items_dir=Path(a.items_dir), out_dir=Path(a.out_dir))
