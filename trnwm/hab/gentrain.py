"""Render MP3D training trajectories (proposal/habitat_train_b.md) in InJePA's train/dev buildings; never Clean150 scenes.
Writes data/robot_nwm/habitat/<scene>_<k>/<t>.jpg and runs/hab_train/trajs.json (poses in our 2D convention).
/mnt/data1/vln/envs/vln-sim/bin/python -u gentrain.py
"""
import os
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from simcore import HabSim, geodesic, yaw_quat  # noqa: E402

SPLITS = Path((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/external/injepa_clean150/scene_splits.json"))
DATA = Path((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/data/robot_nwm/habitat"))
OUT = Path((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/runs/hab_train"))
N_TRAIN, N_DEV, P_RAND, MAX_STEPS, SEED = 40, 20, 0.15, 120, 20261223


def pose2d(env):
    p = env.position(); th = env.yaw()
    return [float(-p[2]), float(-p[0])], th          # X = -z (forward at yaw 0), Y = -x (left); yaw = heading


def main():
    sp = json.load(open(SPLITS))
    assert not set(sp["clean150"]) & (set(sp["train"]) | set(sp["validation"]))
    OUT.mkdir(parents=True, exist_ok=True)
    meta_f = OUT / "trajs.json"
    meta = json.load(open(meta_f)) if meta_f.exists() else {"trajs": []}
    done = {t["name"] for t in meta["trajs"]}
    jobs = [(s, "train", N_TRAIN) for s in sp["train"]] + [(s, "dev", N_DEV) for s in sp["validation"]]
    for si, (scene, role, n) in enumerate(jobs):
        if all(f"{scene}_{k:03d}" in done for k in range(n)):
            continue
        env = HabSim(scene); pf = env.sim.pathfinder
        rng = np.random.default_rng(SEED + si); pf.seed(SEED + si)
        k, tries = 0, 0
        while k < n and tries < 5000:
            tries += 1
            s = pf.get_random_navigable_point(); g = pf.get_random_navigable_point()
            if abs(s[1] - g[1]) > 0.3 or not (3 <= geodesic(env.sim, s, g) <= 12):
                continue
            env.reset(s, yaw_quat(rng.uniform(-np.pi, np.pi)))
            fol = env.sim.make_greedy_follower(0, goal_radius=0.5)
            frames, poses = [env.obs()], [pose2d(env)]
            for _ in range(MAX_STEPS):
                try:
                    a = fol.next_action_along(np.array(g, np.float32))
                except Exception:
                    a = None
                if a is None:
                    break
                if rng.random() < P_RAND:
                    a = str(rng.choice(["move_forward", "turn_left", "turn_right"]))
                frames.append(env.step(a)); poses.append(pose2d(env))
            if len(frames) < 12:
                continue
            name = f"{scene}_{k:03d}"
            d = DATA / name; d.mkdir(parents=True, exist_ok=True)
            for t, im in enumerate(frames):
                Image.fromarray(im).save(d / f"{t}.jpg", quality=90)
            meta["trajs"].append({"name": name, "scene": scene, "role": role, "positions": [p for p, _ in poses],
                                  "yaw": [y for _, y in poses]})
            k += 1
        env.close()
        json.dump(meta, open(meta_f, "w"))
        print(f"[gentrain] {si + 1}/{len(jobs)} {scene} ({role}): {k} trajectories, total frames "
              f"{sum(len(t['yaw']) for t in meta['trajs'])}", flush=True)


if __name__ == "__main__":
    main()
