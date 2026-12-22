"""Dev image-goal tasks in InJePA's 11 dev buildings (scene_splits.json "validation"), built with the Clean150 rules
(external/injepa_clean150/clean150_construction.json) except the manual image inspection. Never touches Clean150 scenes.

/mnt/data1/vln/envs/vln-sim/bin/python -u devtasks.py rulecheck   # recompute Clean150 orientations from the rules
/mnt/data1/vln/envs/vln-sim/bin/python -u devtasks.py build       # -> runs/hab_pilot/dev_tasks.json
"""
import os
import json
import sys
from pathlib import Path

import habitat_sim
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from simcore import CAM_Y, CLEAN150, HFOV, H, W, HabSim, facing, geodesic, yaw_quat  # noqa: E402

SPLITS = Path((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/external/injepa_clean150/scene_splits.json"))
OUT = Path((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/runs/hab_pilot"))
BINS = [5, 6, 7, 8, 9, 10]
QUOTA = [1, 1, 2, 2, 1]                 # per building -> 7 tasks; Clean150 bin shares 5/15/25/35/20 %
SEED = 20261222


def path_points(sim, a, b):
    p = habitat_sim.ShortestPath(); p.requested_start = np.array(a, np.float32); p.requested_end = np.array(b, np.float32)
    return [np.array(x) for x in p.points] if sim.pathfinder.find_path(p) else None


def point_along(pts, dist, from_end=False):
    """Point at arc length `dist` along the polyline (from the start, or from the end backwards)."""
    pts = pts[::-1] if from_end else pts
    acc = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        seg = np.linalg.norm(b - a)
        if acc + seg >= dist and seg > 0:
            return a + (b - a) * (dist - acc) / seg
        acc += seg
    return pts[-1]


def total_turn_deg(pts):
    v = [(b - a)[[0, 2]] for a, b in zip(pts[:-1], pts[1:])]
    v = [x for x in v if np.linalg.norm(x) > 1e-6]
    t = 0.0
    for a, b in zip(v[:-1], v[1:]):
        c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        t += np.degrees(np.arccos(np.clip(c, -1, 1)))
    return t


def orientations(sim, s, g):
    pts = path_points(sim, s, g)
    ys = facing(s, point_along(pts, 1.0))
    pre = point_along(pts, 1.0, from_end=True)
    yg = facing(pre, g)
    return ys, yg, pts


def ang(q):
    return 2 * np.arctan2(q[1], q[3])


def rulecheck():
    tasks = json.load(open(CLEAN150))["tasks"]
    by = {}
    for t in tasks:
        by.setdefault(t["scene_id"], []).append(t)
    errs = []
    for scene, ts in by.items():
        env = HabSim(scene)
        for t in ts:
            ys, yg, _ = orientations(env.sim, t["start_position"], t["goal_position"])
            d = lambda a, b: abs(np.degrees(np.arctan2(np.sin(a - b), np.cos(a - b))))
            errs.append((d(ys, ang(t["start_rotation_xyzw"])), d(yg, ang(t["goal_rotation_xyzw"]))))
        env.close()
    e = np.array(errs)
    print(f"[rulecheck] start yaw |ours - recorded| deg: median {np.median(e[:, 0]):.3f} max {e[:, 0].max():.3f}; "
          f"goal yaw: median {np.median(e[:, 1]):.3f} max {e[:, 1].max():.3f}; within 1 deg: {(e[:, 0] < 1).mean():.2f} / {(e[:, 1] < 1).mean():.2f}", flush=True)


def visible(env, s, ys, g):
    """Goal point at camera height inside the start frustum with an unobstructed line of sight (sim depth)."""
    env.reset(s, yaw_quat(ys))
    dep = env.depth()
    rel = np.asarray(g, float) - np.asarray(s, float)
    c, sn = np.cos(ys), np.sin(ys)
    fwd = np.array([-sn, -c]); right = np.array([c, -sn])               # horizontal (x, z)
    z = float(np.dot(rel[[0, 2]], fwd)); x = float(np.dot(rel[[0, 2]], right)); y = 0.0    # goal at camera height
    if z <= 0.1:
        return False
    f = (W / 2) / np.tan(np.radians(HFOV) / 2)
    u, v = W / 2 + f * x / z, H / 2 - f * y / z
    if not (0 <= u < W and 0 <= v < H):
        return False
    return bool(dep[int(v), int(u)] >= z - 0.25)


def follower_ok(env, s, ys, g):
    env.reset(s, yaw_quat(ys))
    fol = env.sim.make_greedy_follower(0, goal_radius=0.75)
    turn = 0.0
    for _ in range(200):
        try:
            a = fol.next_action_along(np.array(g, np.float32))
        except Exception:
            return False
        if a is None:
            return False
        env.sim.step(a); turn += 15.0 if a != "move_forward" else 0.0
        if geodesic(env.sim, env.position(), g) < 1.0:
            return turn <= 180.0
    return False


def forward_probe(env, s, ys):
    env.reset(s, yaw_quat(ys))
    p0 = np.array(env.position()); env.sim.step("move_forward"); d = np.array(env.position()) - p0
    fwd = np.array([-np.sin(ys), -np.cos(ys)]); right = np.array([np.cos(ys), -np.sin(ys)])
    return float(np.dot(d[[0, 2]], fwd)) >= 0.20 and abs(float(np.dot(d[[0, 2]], right))) <= 0.05


def black_ok(img):
    return float((img.reshape(-1, 3).max(1) == 0).mean()) <= 0.5


def build():
    scenes = json.load(open(SPLITS))["validation"]
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = []
    for si, scene in enumerate(sorted(scenes)):
        env = HabSim(scene, depth=True)
        pf = env.sim.pathfinder
        got = [0] * len(QUOTA); tries = 0
        rng = np.random.default_rng(SEED + 1000 * si); pf.seed(SEED + 1000 * si)
        while sum(got) < sum(QUOTA) and tries < 20000:
            tries += 1
            s = pf.get_random_navigable_point(); g = pf.get_random_navigable_point()
            if not (np.isfinite(s).all() and np.isfinite(g).all()) or abs(s[1] - g[1]) > 0.3:
                continue
            gd = geodesic(env.sim, s, g)
            if not (5 <= gd < 10):
                continue
            b = int(np.searchsorted(BINS, gd, side="right") - 1)
            if got[b] >= QUOTA[b] or gd / max(np.linalg.norm(np.asarray(g) - np.asarray(s)), 1e-6) > 1.3:
                continue
            if pf.distance_to_closest_obstacle(s, 1.0) < 0.2 or pf.distance_to_closest_obstacle(g, 1.0) < 0.2:
                continue
            ys, yg, pts = orientations(env.sim, s, g)
            if pts is None or total_turn_deg(pts) > 120 or not visible(env, s, ys, g) or not forward_probe(env, s, ys):
                continue
            if not follower_ok(env, s, ys, g):
                continue
            if not black_ok(env.reset(s, yaw_quat(ys))) or not black_ok(env.render_at(g, yaw_quat(yg))):
                continue
            got[b] += 1
            tasks.append({"task_index": len(tasks), "episode_id": f"{scene}_dev{len(tasks):03d}", "scene_id": scene,
                          "start_position": [float(x) for x in s], "start_rotation_xyzw": yaw_quat(ys),
                          "goal_position": [float(x) for x in g], "goal_rotation_xyzw": yaw_quat(yg),
                          "success_radius_m": 1.0, "initial_geodesic_distance_m": gd})
        env.close()
        print(f"[devtasks] {scene}: {sum(got)} tasks ({tries} samples)", flush=True)
    rng = None
    json.dump({"schema": "trnwm_hab_dev_v1", "rules": "Clean150 construction rules (clean150_construction.json) without manual image "
               "inspection; InJePA dev buildings; seed " + str(SEED), "tasks": tasks}, open(OUT / "dev_tasks.json", "w"), indent=1)
    g = [t["initial_geodesic_distance_m"] for t in tasks]
    print(f"[devtasks] {len(tasks)} tasks; mean geodesic {np.mean(g):.2f} m", flush=True)


if __name__ == "__main__":
    {"rulecheck": rulecheck, "build": build}[sys.argv[1]]()
