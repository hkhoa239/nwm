"""S5 (proposal/solutions_v4.md): representative evaluation items, fixed BEFORE any model is run on them.

Rule (frozen 2026-12-11): for each dataset, enumerate every window (trajectory, t) of the NWM *test* trajectories with
3 <= t and t + 8 <= L - 1 (context frames t-3..t, goal t+8), take a seed-0 permutation of all windows, and keep the first
N windows whose 12 images t-3..t+8 exist on disk. Uniform over windows = uniform over driving time, so the items'
speed distribution matches the test trajectories (unlike NWM's 100-item sets, runs/v3/speed_shift.json).

GO Stanford (never used by TR-NWM): trajectories named in NWM's GO Stanford test files (data_splits/go_stanford/test/
rollout.pkl, time.pkl) form the test pool; all other GO Stanford trajectories form a disjoint calibration pool (camera,
height, speed prior of the new robot), stored as split 0 in cache/go_stanford/index.npz.

Each item list is written read-only with its SHA-256, and the hashes are appended to proposal/solutions_v4.md.
python -m trnwm.items
"""
import datetime
import hashlib
import json
from pathlib import Path
import os

import numpy as np

from .config import CACHE, DATA, NWM_SPLITS, RUNS
from .prepare import load_index, load_traj
from .safe_io import load_pickle

N_ITEMS = 200
SEED = 0
OUT = RUNS / "v4" / "items"
PLAN = RUNS.parent / "proposal" / "solutions_v4.md"


def build_go_stanford_index():
    ds = "go_stanford"
    test_names = set()
    for f in ("rollout.pkl", "time.pkl"):
        p = NWM_SPLITS / ds / "test" / f
        if p.exists():
            test_names |= {str(x[0]) for x in load_pickle(p)}
    names, split, lengths, pos, yaw = [], [], [], [], []
    for n in sorted(os.listdir(DATA / ds)):
        d = DATA / ds / n
        p = d / "traj_data.pkl"
        if not p.exists():
            continue
        t = load_traj(p)
        if t is None or len(t[0]) < 12 or not (d / f"{len(t[0]) - 1}.jpg").exists():
            continue
        names.append(n); split.append(1 if n in test_names else 0); lengths.append(len(t[0])); pos.append(t[0]); yaw.append(t[1])
    out = CACHE / ds; out.mkdir(parents=True, exist_ok=True)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    np.savez(out / "index.npz", names=np.array(names), split=np.array(split, np.int8), offsets=offsets,
             positions=np.concatenate(pos).astype(np.float64), yaw=np.concatenate(yaw).astype(np.float64))
    print(f"[index] {ds}: {len(names)} trajectories ({split.count(0)} calibration / {split.count(1)} test; "
          f"{len(test_names)} names in NWM's test files)", flush=True)


def sample(ds, n=N_ITEMS, out=OUT, horizon=8, seed=SEED, exclude_dir=None):
    """horizon: the farthest goal offset an item must support (8 for S5/MatNWM; 32 for M-C, so every item can be
    evaluated at 8, 16 and 32 steps). seed: draw seed (default = the frozen SEED). exclude_dir: item lists whose frames
    [t-3, t+horizon] must not overlap a new item's frames on the same trajectory (Experiment 2: fresh draw vs M-C)."""
    idx = load_index(ds)
    off, names = idx["offsets"], idx["names"]
    win = [(int(i), t) for i in np.where(idx["split"] == 1)[0] for t in range(3, int(off[i + 1] - off[i]) - horizon)]
    if exclude_dir is not None:
        # frames [t-3, t+h] of a new item must not overlap frames [u-3, u+H] of any excluded item on the same trajectory,
        # with H the excluded list's own horizon (8 if the list does not record one)
        used = {}
        for d in ([exclude_dir] if isinstance(exclude_dir, (str, Path)) else exclude_dir):
            if str(d) == "nwm100":
                f = CACHE / ds / "e1_eval.npz"
                if f.exists():
                    for it in np.load(f)["items"]:
                        used.setdefault(str(names[int(it[0])]), []).append((int(it[1]), 8))
                continue
            rec_ = json.load(open(Path(d) / f"{ds}.json"))
            H_ = int(rec_.get("horizon") or 8)
            for nm_, t_ in rec_["items"]:
                used.setdefault(str(nm_), []).append((int(t_), H_))
        win = [(i, t) for i, t in win if all(t - 3 > u + H_ or u - 3 > t + horizon for u, H_ in used.get(str(names[i]), []))]
    order = np.random.default_rng(seed).permutation(len(win))
    items = []
    for k in order:
        i, t = win[k]
        d = DATA / ds / str(names[i])
        if all((d / f"{s}.jpg").exists() for s in range(t - 3, t + horizon + 1)):
            items.append([str(names[i]), int(t)])
        if len(items) == n:
            break
    blob = json.dumps(items, separators=(",", ":")).encode()
    sha = hashlib.sha256(blob).hexdigest()
    P, Y = idx["positions"], idx["yaw"]
    nm = {str(n): j for j, n in enumerate(names)}
    spd = [np.linalg.norm(P[off[nm[n]] + t + 8] - P[off[nm[n]] + t]) / 8 for n, t in items]   # 8-step speed (descriptive)
    rec = {"dataset": ds, "rule": __doc__.split("Rule (frozen 2026-12-11): ")[1].split("\n\n")[0].replace("\n", " "),
           "seed": seed, "horizon": horizon, "excluded_overlap_with": None if exclude_dir is None else str(exclude_dir), "n_items": len(items), "n_windows": len(win), "created": datetime.datetime.now().isoformat(timespec="seconds"),
           "items_sha256": sha, "items": items, "descriptive_mean_8step_speed_m_per_step": float(np.mean(spd))}
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"{ds}.json"
    if f.exists():
        os.chmod(f, 0o644)
    json.dump(rec, open(f, "w"), indent=1)
    os.chmod(f, 0o444)
    print(f"[items] {ds}: {len(items)} of {len(win)} windows, sha256 {sha[:16]}…, mean 8-step speed {np.mean(spd):.3f} m/step", flush=True)
    return ds, len(items), len(win), sha


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_ITEMS)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--title", default="representative item lists (S5)")
    ap.add_argument("--skip-index", action="store_true", help="do not rebuild the GO Stanford index (already built)")
    ap.add_argument("--ds", nargs="+", default=["recon", "scand", "sacson", "tartan", "go_stanford"])
    ap.add_argument("--horizon", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--exclude-dir", nargs="+", default=None, help="item-list dirs (and/or 'nwm100') to exclude by frame overlap")
    a = ap.parse_args()
    from pathlib import Path
    if not a.skip_index:
        build_go_stanford_index()
    recs = [sample(ds, a.n, Path(a.out), a.horizon, a.seed, a.exclude_dir) for ds in a.ds]
    lines = ["", f"## Commit record: {a.title}", "",
             f"Written {datetime.datetime.now().isoformat(timespec='seconds')} by `python -m trnwm.items`, before any model was run on these items. "
             f"The files are read-only, in `{a.out}`.", "",
             "| Dataset | items | windows in pool | SHA-256 of item list |", "|---|---|---|---|"]
    lines += [f"| {d} | {n} | {w} | `{s}` |" for d, n, w, s in recs]
    with open(PLAN, "a") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
