"""Simulator server for the closed-loop agent (runs in the vln-sim env; the agent runs in ~/venvs/trnwm).
Protocol over a Unix socket (multiprocessing.connection); arrays are sent as raw bytes to avoid numpy-version pickles.
  ("task", task_dict)            -> (rgb, goal_rgb, geodesic, pos)
  ("step", action_name)          -> (rgb, geodesic, pos)
  ("depth",)                     -> sim depth of the current view (calibration only)
  ("close",)
"""
import sys
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from simcore import HabSim, geodesic  # noqa: E402


def pack(a):
    a = np.ascontiguousarray(a)
    return (a.tobytes(), a.shape, str(a.dtype))


def main(addr):
    env, scene, goal = None, None, None
    with Listener(addr, family="AF_UNIX", authkey=b"trnwm-hab") as L:
        conn = L.accept()
        while True:
            msg = conn.recv()
            cmd = msg[0]
            if cmd == "task":
                t = msg[1]
                if t["scene_id"] != scene:
                    if env is not None:
                        env.close()
                    env, scene = HabSim(t["scene_id"], depth=True), t["scene_id"]
                goal = t["goal_position"]
                g_rgb = env.render_at(t["goal_position"], t["goal_rotation_xyzw"])
                rgb = env.reset(t["start_position"], t["start_rotation_xyzw"])
                p = env.position()
                conn.send((pack(rgb), pack(g_rgb), geodesic(env.sim, p, goal), [float(x) for x in p]))
            elif cmd == "step":
                rgb = env.step(msg[1]); p = env.position()
                conn.send((pack(rgb), geodesic(env.sim, p, goal), [float(x) for x in p]))
            elif cmd == "depth":
                conn.send(pack(env.depth()))
            elif cmd == "close":
                break
    if env is not None:
        env.close()


if __name__ == "__main__":
    main(sys.argv[1])
