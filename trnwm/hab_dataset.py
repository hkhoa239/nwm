"""Register rendered MP3D trajectories as dataset `habitat` (proposal/habitat_train_b.md).
python -m trnwm.hab_dataset index     # cache/habitat/{index.npz, calib.json}, runs/hab_train/dev_split_v16_plus_hab.json + pose check
"""
import json
import sys

import numpy as np

from .config import CACHE, RUNS

HT = RUNS / "hab_train"


def index():
    meta = json.load(open(HT / "trajs.json"))["trajs"]
    out = CACHE / "habitat"; out.mkdir(parents=True, exist_ok=True)
    names = [t["name"] for t in meta]
    lens = [len(t["yaw"]) for t in meta]
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    pos = np.concatenate([np.array(t["positions"], np.float64) for t in meta])
    yaw = np.concatenate([np.array(t["yaw"], np.float64) for t in meta])
    np.savez(out / "index.npz", names=np.array(names), split=np.zeros(len(names), np.int8), offsets=off, positions=pos, yaw=yaw)
    pil = json.load(open(RUNS / "hab_pilot" / "calib.json"))
    calib = {k: pil[k] for k in ("K_norm", "fov_x_deg", "height_m", "pitch_rad", "depth_scale", "e1_sigma", "speed_prior")}
    calib["camera_source"] = "habitat_pinhole"; calib["height_m_scaled"] = 1.25
    json.dump(calib, open(out / "calib.json", "w"), indent=1)
    dev = json.load(open(RUNS / "v16" / "dev_split.json"))
    dev["habitat"] = [i for i, t in enumerate(meta) if t["role"] == "dev"]
    json.dump(dev, open(HT / "dev_split_v16_plus_hab.json", "w"))
    # pose convention check: a forward action moves ~0.25 m straight ahead; a turn changes yaw by +-15 deg in place
    fw, tl = [], []
    for k in range(min(len(meta), 200)):
        P, Y = np.array(meta[k]["positions"]), np.array(meta[k]["yaw"])
        for t in range(len(Y) - 1):
            d = P[t + 1] - P[t]; c, s = np.cos(Y[t]), np.sin(Y[t])
            rel = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
            dy = np.degrees(np.arctan2(np.sin(Y[t + 1] - Y[t]), np.cos(Y[t + 1] - Y[t])))
            (fw if np.linalg.norm(d) > 0.2 else tl).append((rel[0], rel[1], dy))
    fw, tl = np.array(fw), np.array(tl)
    print(f"[hab_dataset] {len(names)} trajectories ({len(dev['habitat'])} dev), {off[-1]} frames", flush=True)
    print(f"[hab_dataset] forward steps: median rel x {np.median(fw[:, 0]):.3f} m, |y| {np.median(np.abs(fw[:, 1])):.3f} m, |dyaw| "
          f"{np.median(np.abs(fw[:, 2])):.2f} deg; turns: median |dyaw| {np.median(np.abs(tl[:, 2])):.1f} deg", flush=True)


if __name__ == "__main__":
    {"index": index}[sys.argv[1]]()
