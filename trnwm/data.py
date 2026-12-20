"""Cache-backed data access for training and evaluation."""
import json
import numpy as np
import torch

from .config import CACHE, GRID_H, GRID_W
from .prepare import load_index, load_calib


class DSCache:
    """One dataset's cached features/depth, loaded fully into RAM (the data disk is a slow SMR HDD)."""

    def __init__(self, ds, in_ram=True):
        self.ds = ds
        self.idx = load_index(ds)
        self.calib = load_calib(ds)
        rows = np.load(CACHE / ds / "rows.npz")["rows"]
        mm = "r"
        self.feats = np.load(CACHE / ds / "feats.npy", mmap_mode=mm)
        self.depth = np.load(CACHE / ds / "depth.npy", mmap_mode=mm)
        if in_ram:
            self.feats = np.ascontiguousarray(self.feats)
            self.depth = np.ascontiguousarray(self.depth)
        off = self.idx["offsets"]
        self.row_of = np.full(off[-1], -1, dtype=np.int64)
        self.row_of[off[rows[:, 0]] + rows[:, 1]] = np.arange(len(rows))
        self.rows = rows
        K = self.calib["K_norm"]
        self.K = torch.tensor(K, dtype=torch.float32)
        self.h = float(self.calib["height_m"])
        self.pitch = float(self.calib["pitch_rad"])
        self.depth_scale = float(self.calib.get("depth_scale", 1.0))
        from .camera import static_mask
        self.static12 = torch.from_numpy(static_mask(ds, (GRID_H, GRID_W)))   # True = ego-pixel, excluded

    def traj_len(self, i):
        return int(self.idx["offsets"][i + 1] - self.idx["offsets"][i])

    def row(self, i, t):
        return int(self.row_of[self.idx["offsets"][i] + t])

    def pose(self, i, t):
        o = self.idx["offsets"][i] + t
        return self.idx["positions"][o], self.idx["yaw"][o]

    def rel_pose(self, i, t0, t1):
        """Metric SE(2) pose of frame t1 in the body frame of t0 (from odometry)."""
        p0, y0 = self.pose(i, t0)
        p1, y1 = self.pose(i, t1)
        d = p1 - p0
        c, s = np.cos(y0), np.sin(y0)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], np.arctan2(np.sin(y1 - y0), np.cos(y1 - y0))])

    def local_path(self, i, t0, n):
        """Positions of frames t0+1..t0+n in the body frame of t0 (metric), plus final relative yaw."""
        P = np.stack([self.rel_pose(i, t0, t0 + k) for k in range(1, n + 1)])
        return P[:, :2], P[-1, 2]

    def frame(self, r):
        f = torch.from_numpy(np.asarray(self.feats[r], dtype=np.float32))
        d = torch.from_numpy(np.asarray(self.depth[r], dtype=np.float32)) * self.depth_scale
        return f, d

    def nav_eval(self):
        f = CACHE / self.ds / "nav_eval.json"
        return json.load(open(f)) if f.exists() else []


def _rel(P, Y, a, b):
    """Vectorized pose of frames b in the body frames of a (arrays of global frame indices)."""
    d = P[b] - P[a]
    c, s = np.cos(Y[a]), np.sin(Y[a])
    dy = Y[b] - Y[a]
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1], np.arctan2(np.sin(dy), np.cos(dy))], -1)


def _cached_train_frames(c: DSCache):
    """Global frame indices of cached training frames, with their trajectory id and in-trajectory time."""
    off = c.idx["offsets"]
    tr = np.where(c.idx["split"] == 0)[0]
    g, traj, t = [], [], []
    for i in tr:
        L = int(off[i + 1] - off[i])
        ts = np.arange(L)
        ok = c.row_of[off[i] + ts] >= 0
        g.append(off[i] + ts[ok]); traj.append(np.full(ok.sum(), i)); t.append(ts[ok])
    return np.concatenate(g), np.concatenate(traj), np.concatenate(t)


def train_pairs(c: DSCache, offsets=(2, 4, 8, 16)):
    """All (row_src, row_tgt, dx, dy, dtheta) residual-training pairs from cached training frames."""
    P, Y, off = c.idx["positions"], c.idx["yaw"], c.idx["offsets"]
    g, traj, t = _cached_train_frames(c)
    end = off[traj + 1]
    out = []
    for k in offsets:
        ok = g + k < end
        a, b = g[ok], g[ok] + k
        ok2 = c.row_of[b] >= 0
        a, b = a[ok2], b[ok2]
        out.append(np.concatenate([c.row_of[a][:, None], c.row_of[b][:, None], _rel(P, Y, a, b)], 1))
    return np.concatenate(out).astype(np.float64)


def goal_items(c: DSCache, goal_offsets=(6, 8, 10, 12), n_path=8):
    """Path-prior training items: (row_cur, row_goal), arc-length-resampled metric paths (n,8,2), goal pose (n,3)."""
    P, Y, off = c.idx["positions"], c.idx["yaw"], c.idx["offsets"]
    g, traj, t = _cached_train_frames(c)
    end = off[traj + 1]
    rows, paths, goals = [], [], []
    for k in goal_offsets:
        ok = g + k < end
        a = g[ok]
        ok2 = c.row_of[a + k] >= 0
        a = a[ok2]
        steps = a[:, None] + np.arange(1, k + 1)[None]                  # (n,k)
        loc = _rel(P, Y, np.repeat(a[:, None], k, 1), steps)[..., :2]   # (n,k,2)
        paths.append(resample_arclength_batch(loc, n_path))
        goals.append(_rel(P, Y, a, a + k))
        rows.append(np.stack([c.row_of[a], c.row_of[a + k]], 1))
    return np.concatenate(rows), np.concatenate(paths).astype(np.float32), np.concatenate(goals).astype(np.float32)


def resample_arclength_batch(loc, n):
    """loc (N,k,2) polylines excluding the origin -> (N,n,2) uniformly spaced in arc length."""
    Q = np.concatenate([np.zeros((loc.shape[0], 1, 2)), loc], 1)
    S = np.concatenate([np.zeros((loc.shape[0], 1)), np.cumsum(np.linalg.norm(np.diff(Q, axis=1), axis=-1), 1)], 1)  # (N,k+1)
    tgt = S[:, -1:] * (np.arange(1, n + 1) / n)[None]                  # (N,n)
    j = np.clip((S[:, None, :] < tgt[:, :, None]).sum(-1), 1, S.shape[1] - 1)   # segment end index
    s0 = np.take_along_axis(S, j - 1, 1); s1 = np.take_along_axis(S, j, 1)
    w = np.where(s1 - s0 > 1e-9, (tgt - s0) / np.maximum(s1 - s0, 1e-9), 0.0)[..., None]
    q0 = np.take_along_axis(Q, (j - 1)[..., None].repeat(2, -1), 1)
    q1 = np.take_along_axis(Q, j[..., None].repeat(2, -1), 1)
    return q0 + w * (q1 - q0)


def resample_arclength(P, n):
    """Resample a polyline starting at the origin (P excludes the origin) to n points uniformly in arc length."""
    Q = np.concatenate([np.zeros((1, 2)), P], 0)
    seg = np.linalg.norm(np.diff(Q, axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return np.zeros((n, 2))
    tgt = np.linspace(0, s[-1], n + 1)[1:]
    return np.stack([np.interp(tgt, s, Q[:, 0]), np.interp(tgt, s, Q[:, 1])], 1)
