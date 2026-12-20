"""Per-decision latency of the full TR-NWM v3 pipeline at batch size 1 (the deployment setting), by stage.

Unlike the planner timing in eval_offline (which plans on cached features and depth, amortized over a batch of 25),
this times everything a robot would run for one decision, on real frames:
  current frame: DINOv2-S + PCA, MoGe-2 metric depth (num_tokens 900, fp16, as in the caches)
  CPU: Expert 1 (SIFT + PnP, current vs goal image), visual speed (SIFT + PnP, current vs frame t-3)
  planner: posterior, path prior, lattice, Expert-2 renders with the residual (run_cfg, batch 1)
  once per episode (not per decision): DINOv2-S + PCA of the goal image.
Frames come from the Step-3 development items (runs/v4/items/), not the MatNWM test items. No accuracy is computed.

python -m trnwm.latency --ds recon scand --n 30 --out runs/v9/latency.json
"""
import argparse
import json
import os
import subprocess
import time

import cv2
import numpy as np
import torch
from PIL import Image

from .camera import rectifier, static_mask
from .config import CACHE, DATA, DEPTH_H, DEPTH_W, RUNS
from .eval_items import Index, run_cfg
from .eval_offline import load_models
from .expert1_pnp import estimate
from .frontend import Frontend
from .prepare import load_calib
from .speed_table import speed_estimate


def gpu_state():
    q = "name,utilization.gpu,memory.used,memory.total"
    try:
        return subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception as e:
        return f"unavailable ({e})"


def e1_tuple(r):
    return (0, 0.0, 0.0, 0.0, 0, 0.0) if r is None else (1, *r["xi"].tolist(), r["n_inl"], r["rms_px"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", nargs="+", default=["recon", "scand"])
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sync = torch.cuda.synchronize
    fe = Frontend("cuda"); p = np.load(CACHE / "pca.npz"); fe.set_pca(p["mean"], p["comp"])
    tb = json.load(open(RUNS / "v3" / "tune_speedprior.json")); cfg = tb["selected"]["cfg"]
    residual, prior = load_models(tb["residual"], tb["prior"], "cuda")
    out = {"gpu_before": gpu_state(), "loadavg_before": os.getloadavg(), "cpu_count": os.cpu_count(), "cfg": cfg, "datasets": {}}
    for ds in a.ds:
        items = json.load(open(RUNS / "v4" / "items" / f"{ds}.json"))["items"][: a.n + a.warm]
        calib = load_calib(ds); rect = rectifier(ds); s48 = static_mask(ds, (DEPTH_H, DEPTH_W))
        ix = Index(ds); v_fit = ix.train_fit_speed()
        key = "vo_speed_v3" if "vo_speed_v3" in calib else "vo_speed"
        mask = s48 if s48.any() else None
        T = {k: [] for k in ("load_rectify", "dino_pca", "moge_depth", "expert1_cpu", "visual_speed_cpu", "planner", "goal_dino_pca_once")}
        shape = None
        for j, (n, t) in enumerate(items):
            t0 = time.perf_counter()
            ld = lambda tt: (lambda im: rect(im) if rect is not None else im)(np.array(Image.open(DATA / ds / n / f"{tt}.jpg").convert("RGB")))
            cur, goal, past = ld(t), ld(t + 8), ld(t - 3)
            g_cur, g_goal, g_past = (cv2.cvtColor(im, cv2.COLOR_RGB2GRAY) for im in (cur, goal, past))
            shape = cur.shape
            t1 = time.perf_counter()
            x = torch.from_numpy(np.ascontiguousarray(cur[None])).permute(0, 3, 1, 2)
            xg = torch.from_numpy(np.ascontiguousarray(goal[None])).permute(0, 3, 1, 2)
            sync(); t2 = time.perf_counter()
            fc = fe.project(fe.dino_tokens(x)); sync(); t3 = time.perf_counter()
            dc = fe.depth_grid(x, calib["fov_x_deg"]); sync(); t4 = time.perf_counter()
            fg = fe.project(fe.dino_tokens(xg)); sync(); t5 = time.perf_counter()
            d = dc[0].float().cpu().numpy(); d[s48] = 0
            t6 = time.perf_counter()
            e1 = e1_tuple(estimate(g_cur, g_goal, d, calib["K_norm"], float(calib["height_m"]), float(calib["pitch_rad"]), mask=mask))
            t7 = time.perf_counter()
            spd = e1_tuple(estimate(g_cur, g_past, d, calib["K_norm"], float(calib["height_m"]), float(calib["pitch_rad"]), mask=mask))
            t8 = time.perf_counter()
            z = {"feats_c": fc.cpu().numpy(), "feats_g": fg.cpu().numpy(), "depth_c": d[None].astype(np.float16),
                 "e1_est": np.array([e1], dtype=np.float64), "speed_est": np.array([spd], dtype=np.float64)}
            sp = speed_estimate(z["speed_est"], calib, key)
            sync(); t9 = time.perf_counter()
            run_cfg(ds, z, calib, residual, prior, cfg, sp, v_fit, bs=1, seed=0)
            sync(); t10 = time.perf_counter()
            if j < a.warm:
                continue
            for k, v in (("load_rectify", t1 - t0), ("dino_pca", t3 - t2), ("moge_depth", t4 - t3), ("goal_dino_pca_once", t5 - t4),
                         ("expert1_cpu", t7 - t6), ("visual_speed_cpu", t8 - t7), ("planner", t10 - t9)):
                T[k].append(v)
        per_dec = np.array(T["dino_pca"]) + np.array(T["moge_depth"]) + np.array(T["expert1_cpu"]) + np.array(T["visual_speed_cpu"]) + np.array(T["planner"])
        st = {k: {"median_ms": 1000 * float(np.median(v)), "p90_ms": 1000 * float(np.percentile(v, 90))} for k, v in T.items()}
        st["per_decision_sequential_excl_io"] = {"median_ms": 1000 * float(np.median(per_dec)), "p90_ms": 1000 * float(np.percentile(per_dec, 90))}
        out["datasets"][ds] = {"n": len(T["planner"]), "image_hw": list(shape[:2]), "stages": st}
        print(ds, json.dumps({k: round(v["median_ms"], 1) for k, v in st.items()}), flush=True)
    out["gpu_after"] = gpu_state(); out["loadavg_after"] = os.getloadavg()
    json.dump(out, open(a.out, "w"), indent=1)
    print("wrote", a.out, "| GPU before:", out["gpu_before"], "| loadavg:", [round(x, 1) for x in out["loadavg_before"]], flush=True)


if __name__ == "__main__":
    main()
