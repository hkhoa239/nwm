"""Learned metric path prior (proposal §5.6, Prop. 8).

Outputs arc-length-parametrized metric paths (8 points, body frame) as a Gaussian mixture around M anchor paths.
Inputs are camera-invariant: a summary of the lifted geometry/features and the goal-posterior summary.
No speed, camera parameters or robot identity are given.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import GRID_H, GRID_W


def kmeans_paths(paths, M=64, iters=50, seed=0):
    rng = np.random.default_rng(seed)
    X = paths.reshape(len(paths), -1)
    C = X[rng.choice(len(X), M, replace=False)]
    for _ in range(iters):
        d = ((X[:, None, :] - C[None]) ** 2).sum(-1) if len(X) < 20000 else None
        if d is None:
            lab = np.concatenate([((X[s:s + 20000, None, :] - C[None]) ** 2).sum(-1).argmin(1) for s in range(0, len(X), 20000)])
        else:
            lab = d.argmin(1)
        for m in range(M):
            sel = X[lab == m]
            C[m] = sel.mean(0) if len(sel) else X[rng.integers(len(X))]
    return C.reshape(M, -1, 2).astype(np.float32)


class PathPrior(nn.Module):
    def __init__(self, anchors, feat_dim=128, d=192, goal_dim=7):
        super().__init__()
        self.goal_dim = goal_dim                                             # 7 (v1/v2) or 10 (v3: + speed summary)
        self.register_buffer("anchors", torch.as_tensor(anchors))           # (M,8,2)
        M, T, _ = anchors.shape
        self.M, self.T = M, T
        self.ctx = nn.Sequential(nn.Conv2d(2 * feat_dim + 2, d, 3, padding=1), nn.GELU(), nn.Conv2d(d, d, 3, stride=2, padding=1), nn.GELU(),
                                 nn.Conv2d(d, d, 3, stride=2, padding=1), nn.GELU(), nn.AdaptiveAvgPool2d(1))
        self.goal = nn.Sequential(nn.Linear(goal_dim, d), nn.GELU(), nn.Linear(d, d))
        self.trunk = nn.Sequential(nn.Linear(2 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, 2 * d), nn.GELU())
        self.logit = nn.Linear(2 * d, M)
        self.offset = nn.Linear(2 * d, M * T * 2)
        self.logsig = nn.Linear(2 * d, M)
        nn.init.zeros_(self.offset.weight); nn.init.zeros_(self.offset.bias)

    def forward(self, feat, feat_goal, depth_grid, height_grid, goal):
        """feat/feat_goal (B,D,12,16) current and goal-image features (the goal features are the pooled goal evidence
        of proposal §5.6); depth_grid/height_grid (B,12,16): range and body-frame height of each current patch."""
        x = torch.cat([feat, feat_goal, torch.log1p(depth_grid)[:, None], height_grid[:, None]], 1)
        h = self.trunk(torch.cat([self.ctx(x).flatten(1), self.goal(goal)], -1))
        logits = self.logit(h)
        mu = self.anchors[None] + self.offset(h).view(-1, self.M, self.T, 2)
        logsig = self.logsig(h).clamp(-4, 1)
        return logits, mu, logsig

    @staticmethod
    def log_prob(logits, mu, logsig, paths):
        """log pi(paths) for paths (B,N,8,2) under the mixture (B,M,...). Returns (B,N)."""
        B, N = paths.shape[:2]
        T = mu.shape[2]
        d2 = ((paths[:, :, None] - mu[:, None]) ** 2).sum((-1, -2))       # (B,N,M)
        var = torch.exp(2 * logsig)[:, None]                                 # (B,1,M)
        # isotropic Gaussian over the 2T path coordinates: -d^2/(2 s^2) - 2T log s - T log(2 pi)
        lg = -0.5 * d2 / var - T * (2 * logsig[:, None]) - T * math.log(2 * math.pi)
        return torch.logsumexp(F.log_softmax(logits, -1)[:, None] + lg, -1)

    def nll(self, logits, mu, logsig, gt):
        return -self.log_prob(logits, mu, logsig, gt[:, None])[:, 0].mean()
