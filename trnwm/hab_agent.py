"""Habitat closed-loop pilot (a), zero-shot (pre-registered in proposal/habitat_pilot_a.md). Runs in ~/venvs/trnwm and
drives the simulator server (trnwm/hab/simserver.py) in the vln-sim env over a Unix socket.

python -m trnwm.hab_agent calib            # depth scale (sim depth / MoGe) on dev start images -> runs/hab_pilot/calib.json
python -m trnwm.hab_agent run S-32         # agents: RANDOM, E1, PRIOR, S-32
python -m trnwm.hab_agent report
"""
import json
import os
import subprocess
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import geometry as G
from .config import CACHE, GRID_H, GRID_W, RUNS
from .goal import patch_points, speed_summary, summary_from_posterior
from .goal_table import e1_evidence
from .prepare import load_calib

HAB = Path(__file__).parent / "hab"
SIMPY = (os.environ.get("TRNWM_VLN", "/mnt/data1/vln") + "/envs/vln-sim/bin/python")
OUT = RUNS / "hab_pilot"
TASKS = OUT / "dev_tasks.json"
AGENTS = ("RANDOM", "E1", "PRIOR", "S-32")
HORIZON, V_STEP, V_SD = 8, 0.25, 0.04
LOOKAHEAD_M, FWD_CONE_DEG = 0.75, 7.5
MAX_STEPS = 200


# ---------------------------------------------------------------- simulator client
def unpack(b):
    return np.frombuffer(b[0], dtype=b[2]).reshape(b[1])


class Sim:
    def __init__(self, log_dir=None):
        self.addr = f"/tmp/trnwm_hab_{os.getpid()}.sock"
        if os.path.exists(self.addr):
            os.remove(self.addr)
        self.log = open((log_dir or OUT) / f"simserver_{os.getpid()}.log", "w")
        self.proc = subprocess.Popen([SIMPY, "-u", str(HAB / "simserver.py"), self.addr], stdout=self.log, stderr=subprocess.STDOUT)
        t0 = time.time()
        while not os.path.exists(self.addr):
            if self.proc.poll() is not None or time.time() - t0 > 1200:
                raise RuntimeError("simulator server did not start (see simserver log)")
            time.sleep(1)
        self.conn = Client(self.addr, family="AF_UNIX", authkey=b"trnwm-hab")

    def task(self, t):
        self.conn.send(("task", t)); rgb, g, d, p = self.conn.recv()
        return unpack(rgb), unpack(g), d, np.array(p)

    def step(self, a):
        self.conn.send(("step", a)); rgb, d, p = self.conn.recv()
        return unpack(rgb), d, np.array(p)

    def depth(self):
        self.conn.send(("depth",)); return unpack(self.conn.recv())

    def close(self):
        try:
            self.conn.send(("close",)); self.proc.wait(timeout=60)
        except Exception:
            self.proc.kill()


# ---------------------------------------------------------------- front end and calibration
def frontend():
    from .frontend import Frontend
    fe = Frontend("cuda")
    p = np.load(CACHE / "pca.npz"); fe.set_pca(p["mean"], p["comp"])
    return fe


def to_t(rgb):
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None]


def make_calib(depth_scale):
    sig = [load_calib(d)["e1_sigma"] for d in ("recon", "scand", "sacson", "tartan")]
    e1s = {k: float(np.median([s[k] for s in sig if k in s])) for k in sig[0]}
    fxn = 0.5 / np.tan(np.radians(79.0 / 2))
    return {"K_norm": [fxn, fxn * 640 / 480, 0.5, 0.5], "fov_x_deg": 79.0, "height_m": 1.25 / depth_scale, "pitch_rad": 0.0,
            "depth_scale": depth_scale, "e1_sigma": e1s, "speed_prior": {"v_mean": V_STEP, "v_std": V_SD},
            "note": "zero-shot Habitat adapter (proposal/habitat_pilot_a.md); height_m in MoGe units so height_m*depth_scale = 1.25 m"}


@torch.no_grad()
def calib():
    tasks = json.load(open(TASKS))["tasks"]
    fe = frontend(); sim = Sim(); r = []
    try:
        for t in tasks:
            rgb, _, _, _ = sim.task(t)
            dm = fe.depth_grid(to_t(rgb), 79.0).float()[0].cpu().numpy()                     # (48,64) MoGe z-depth
            ds = torch.from_numpy(sim.depth().astype(np.float32))[None, None]
            m = (ds > 0).float()
            dsp = (F.adaptive_avg_pool2d(ds * m, dm.shape) / F.adaptive_avg_pool2d(m, dm.shape).clamp(min=1e-6))[0, 0].numpy()
            ok = (dm > 0) & (dsp > 0.3) & (dsp < 10)
            r.append(np.median(dsp[ok] / dm[ok]))
    finally:
        sim.close()
    s = float(np.median(r))
    c = make_calib(s); c["depth_scale_per_task_iqr"] = [float(np.percentile(r, 25)), float(np.percentile(r, 75))]
    json.dump(c, open(OUT / "calib.json", "w"), indent=1)
    print(f"[calib] depth scale {s:.4f} (IQR {c['depth_scale_per_task_iqr']}) over {len(r)} dev start images", flush=True)


# ---------------------------------------------------------------- one planning step
class Agent:
    def __init__(self, name, calib, wm=None):
        self.name, self.c = name, calib
        self.fe = frontend()
        from .eval_offline import load_models
        wm = Path(wm) if wm else RUNS / "v17" / "W3" / "residual.pt"                       # default: W3, as in the zero-shot runs
        self.w3, self.prior = load_models(str(wm), str(RUNS / "v3" / "prior_speed" / "prior.pt"), "cuda")
        if self.w3 is None or self.prior is None:                                          # load_models returns None silently
            raise FileNotFoundError(f"world model or path prior missing: {wm}")
        s = calib["depth_scale"]
        self.K = torch.tensor(calib["K_norm"], dtype=torch.float32, device="cuda")[None]
        self.h, self.p = calib["height_m"] * s, calib["pitch_rad"]
        self.cal = (self.K, torch.full((1,), self.h, device="cuda"), torch.full((1,), self.p, device="cuda"))

    @torch.no_grad()
    def encode(self, rgb):
        x = to_t(rgb)
        f = self.fe.project(self.fe.dino_tokens(x)).float()
        d = self.fe.depth_grid(x, self.c["fov_x_deg"]).float()                                  # unscaled MoGe depth
        return f, d

    def set_goal(self, g_rgb):
        self.fg, _ = self.encode(g_rgb)
        self.g_gray = np.array(Image.fromarray(g_rgb).convert("L"))

    def expert1(self, rgb, d_unscaled):
        from .expert1_pnp import estimate
        try:
            r = estimate(np.array(Image.fromarray(rgb).convert("L")), self.g_gray, d_unscaled[0].cpu().numpy(),
                         self.c["K_norm"], self.c["height_m"], self.c["pitch_rad"])
        except Exception:
            r = None
        if r is None:
            return np.array([[0, 0.0, 0.0, 0.0, 0, 0.0]])
        x, y, yaw = r["xi"].tolist()
        L = HORIZON * V_STEP / self.c["depth_scale"]                                            # cap at the horizon (MoGe units)
        n = np.hypot(x, y)
        if n > L:
            x, y = x * L / n, y * L / n
        return np.array([[1, x, y, yaw, r["n_inl"], r["rms_px"]]])

    @torch.no_grad()
    def plan(self, rgb, rng):
        if self.name == "RANDOM":
            return str(rng.choice(["move_forward", "turn_left", "turn_right"])), {}
        fc, du = self.encode(rgb)
        est = self.expert1(rgb, du)
        info = {"e1_ok": int(est[0, 0])}
        if self.name == "E1":
            if est[0, 0] > 0:
                return bearing_action(np.degrees(np.arctan2(est[0, 2], est[0, 1]))), info
            return "move_forward", info
        T = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device="cuda")
        dc = du * self.c["depth_scale"]
        em, es_, _ = e1_evidence(est, self.c)
        okt = T(est[:, 0] > 0)
        Xp, vp = patch_points(dc, *self.cal)
        dgrid = torch.where(vp, Xp[..., :2].norm(dim=-1), torch.zeros_like(vp, dtype=torch.float)).view(1, GRID_H, GRID_W)
        hgrid = torch.where(vp, Xp[..., 2], torch.zeros_like(vp, dtype=torch.float)).view(1, GRID_H, GRID_W)
        gsum = summary_from_posterior(T(em), T(es_), okt, T(est[:, 4]))
        if self.prior.goal_dim == 10:
            gsum = torch.cat([gsum, speed_summary(T([HORIZON * V_STEP]), T([HORIZON * V_SD]), torch.zeros(1, device="cuda"))], -1)
        ctx = {"feat_c": fc, "depth_c": dc, "cal_c": self.cal, "feat_g": self.fg, "cal_g": self.cal,
               "prior_in": (fc, self.fg, dgrid, hgrid, gsum)}
        if self.name == "PRIOR":
            logits, mu, _ = self.prior(*ctx["prior_in"])
            xy = mu[0, logits[0].argmax()]
        else:
            from .simple_planner import simple_plan
            xy, _ = simple_plan(self.prior, self.w3, ctx, 32)
            xy = xy[0]
        return path_action(xy.cpu().numpy()), info


def bearing_action(b_deg):
    if abs(b_deg) <= FWD_CONE_DEG:
        return "move_forward"
    return "turn_left" if b_deg > 0 else "turn_right"


def path_action(xy):
    d = np.linalg.norm(xy, axis=1)
    k = int(np.argmax(d >= LOOKAHEAD_M)) if (d >= LOOKAHEAD_M).any() else len(xy) - 1
    return bearing_action(np.degrees(np.arctan2(xy[k, 1], xy[k, 0])))


# ---------------------------------------------------------------- episodes
def run(name, tasks_path=TASKS, out_dir=OUT, seed=None, wm=None):
    """Defaults reproduce the dev pilot exactly. With seed set (Clean150 test runs): torch is seeded and the output file
    is episodes_<name>_s<seed>.json; the depth calibration always comes from the dev pilot (runs/hab_pilot/calib.json)."""
    calib_ = json.load(open(OUT / "calib.json"))
    tasks = json.load(open(tasks_path))["tasks"]
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if seed is not None:
        torch.manual_seed(seed)
    agent = Agent(name, calib_, wm); sim = Sim(out_dir)
    out_f = out_dir / (f"episodes_{name}.json" if seed is None else f"episodes_{name}_s{seed}.json")
    res = json.load(open(out_f)) if out_f.exists() else {}
    try:
        for t in tasks:
            key = str(t["task_index"])
            if key in res:
                continue
            rng = np.random.default_rng(t["task_index"] if seed is None else 100000 * seed + t["task_index"])
            rgb, g_rgb, d0, p = sim.task(t)
            agent.set_goal(g_rgb)
            path, dmin, success, acts, coll, e1ok, t0 = 0.0, d0, False, [], 0, [], time.time()
            d = d0
            for k in range(MAX_STEPS):
                a, info = agent.plan(rgb, rng)
                rgb, d, p2 = sim.step(a)
                mv = float(np.linalg.norm((p2 - p)[[0, 2]]))
                path += mv; coll += int(a == "move_forward" and mv < 0.05); p = p2
                acts.append({"move_forward": "F", "turn_left": "L", "turn_right": "R"}[a]); e1ok.append(info.get("e1_ok", -1)); dmin = min(dmin, d)
                if d < 1.0:
                    success = True
                    break
            spl = float(success) * d0 / max(d0, path)
            res[key] = {"scene": t["scene_id"], "success": success, "spl": spl, "steps": len(acts), "geo0": d0, "geo_final": d,
                        "geo_min": dmin, "path_m": path, "collisions": coll, "actions": "".join(acts),
                        "e1_ok_rate": float(np.mean([x for x in e1ok if x >= 0])) if any(x >= 0 for x in e1ok) else None,
                        "sec": time.time() - t0}
            json.dump(res, open(out_f, "w"))
            print(f"[{name}] task {key} {t['scene_id']}: {'SUCCESS' if success else 'fail'} in {len(acts)} steps, geo {d0:.2f} -> {d:.2f} "
                  f"(min {dmin:.2f}), collisions {coll}, {time.time() - t0:.0f}s", flush=True)
    finally:
        sim.close()


def report():
    from .eval_simple import boot_draws, ci
    tasks = json.load(open(TASKS))["tasks"]
    R = {a: json.load(open(OUT / f"episodes_{a}.json")) for a in AGENTS if (OUT / f"episodes_{a}.json").exists()}
    keys = [str(t["task_index"]) for t in tasks]
    grp = np.array([t["scene_id"] for t in tasks])
    col = lambda a, f: np.array([float(R[a][k][f]) for k in keys])
    f = lambda v: f"{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]"
    L = ["# Habitat pilot (a): zero-shot closed loop on dev tasks\n",
         f"Generated by `python -m trnwm.hab_agent report`. Pre-registration: `proposal/habitat_pilot_a.md`. {len(keys)} dev tasks in 11 "
         "InJePA dev buildings (Clean150 rules); Clean150 settings; one seed. [ ] = 95% bootstrap CI clustered by building. Exploratory.\n",
         "| Agent | SR | SPL | progress (m) | final geodesic (m) | min geodesic (m) | collisions / episode | Expert 1 ok rate | actions F / L / R |",
         "|---|---|---|---|---|---|---|---|---|"]
    for a in R:
        if any(k not in R[a] for k in keys):
            L.append(f"| {a} | incomplete ({sum(k in R[a] for k in keys)}/{len(keys)}) | | | | | | | |"); continue
        sr, spl = col(a, "success"), col(a, "spl"); prog = col(a, "geo0") - col(a, "geo_final")
        stat = lambda x: [float(x.mean()), *ci(boot_draws(x, grp))]
        acts = "".join(R[a][k]["actions"] for k in keys)
        e1 = [R[a][k]["e1_ok_rate"] for k in keys if R[a][k]["e1_ok_rate"] is not None]
        L.append(f"| {a} | {f(stat(sr))} | {f(stat(spl))} | {f(stat(prog))} | {col(a, 'geo_final').mean():.2f} | {col(a, 'geo_min').mean():.2f} | "
                 f"{col(a, 'collisions').mean():.1f} | {np.mean(e1) if e1 else float('nan'):.2f} | "
                 f"{acts.count('F') / len(acts):.2f} / {acts.count('L') / len(acts):.2f} / {acts.count('R') / len(acts):.2f} |")
    (OUT / "PILOT_A_RESULTS.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] == "run" and len(sys.argv) > 3:                 # run AGENT TASKS OUT_DIR SEED [WORLD_MODEL_CKPT]
        run(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]), sys.argv[6] if len(sys.argv) > 6 else None)
    else:
        {"calib": calib, "run": lambda: run(sys.argv[2]), "report": report}[sys.argv[1]]()
