"""Habitat setup check (run in the vln-sim env, habitat-sim 0.3.3): Clean150 tasks under InJePA's simulator settings.

For every task: our geodesic start->goal vs the recorded initial geodesic; a greedy geodesic follower (reference
follower) with forward 0.25 m / turn 15 deg must reach geodesic < 1 m within 200 steps; goal image rendered and saved.
/mnt/data1/vln/envs/vln-sim/bin/python -u sim_check.py
"""
import os
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from simcore import CLEAN150, HabSim, geodesic  # noqa: E402

OUT = Path((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/runs/hab_setup"))


def main():
    tasks = json.load(open(CLEAN150))["tasks"]
    (OUT / "goal_images").mkdir(parents=True, exist_ok=True)
    rows = []
    by_scene = {}
    for t in tasks:
        by_scene.setdefault(t["scene_id"], []).append(t)
    for scene, ts in by_scene.items():
        t0 = time.time(); env = HabSim(scene); print(f"[check] {scene}: loaded in {time.time() - t0:.1f}s, {len(ts)} tasks", flush=True)
        for t in ts:
            g_ours = geodesic(env.sim, t["start_position"], t["goal_position"])
            goal_rgb = env.render_at(t["goal_position"], t["goal_rotation_xyzw"])
            from PIL import Image
            Image.fromarray(goal_rgb).save(OUT / "goal_images" / f"{t['task_index']:03d}.jpg", quality=92)
            env.reset(t["start_position"], t["start_rotation_xyzw"])
            follower = env.sim.make_greedy_follower(0, goal_radius=0.75)
            steps, reached, d = 0, False, g_ours
            while steps < 200:
                try:
                    a = follower.next_action_along(np.array(t["goal_position"], dtype=np.float32))
                except Exception:                                    # follower error: count as not reached
                    break
                if a is None:
                    break
                env.sim.step(a); steps += 1
                d = geodesic(env.sim, env.position(), t["goal_position"])
                if d < 1.0:
                    reached = True
                    break
            rows.append({"task_index": t["task_index"], "scene": scene, "geo_recorded": t["initial_geodesic_distance_m"], "geo_ours": g_ours,
                         "follower_reached": reached, "follower_steps": steps, "follower_final_geo": d})
        env.close()
        json.dump(rows, open(OUT / "sim_check.json", "w"), indent=1)
    g = np.array([[r["geo_recorded"], r["geo_ours"]] for r in rows])
    dg = np.abs(g[:, 0] - g[:, 1])
    print(f"[check] tasks {len(rows)} | |geo ours - recorded|: mean {dg.mean():.4f} max {dg.max():.4f} m, >0.05 m: {(dg > 0.05).sum()}", flush=True)
    print(f"[check] reference follower reached {sum(r['follower_reached'] for r in rows)}/{len(rows)} within 200 steps; "
          f"median steps {np.median([r['follower_steps'] for r in rows]):.0f}", flush=True)


if __name__ == "__main__":
    main()
