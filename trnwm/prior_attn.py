"""v25 path prior: attention over image positions instead of a globally averaged feature map (proposal/prior_v25.md).

Same inputs, anchors, mixture outputs and loss as PathPrior, so it is a drop-in replacement. PathPrior concatenates the current and
goal maps cell by cell and averages the result over the image, so it cannot match a landmark that moved between the two views.
Here every current cell can attend to every goal cell, and a readout token collects the evidence.
"""
import torch
import torch.nn as nn

from .config import GRID_H, GRID_W
from .prior import PathPrior


class AttnPathPrior(PathPrior):
    def __init__(self, anchors, feat_dim=128, d=256, layers=4, heads=4, goal_dim=10, drop=0.1):
        super().__init__(anchors, feat_dim, 8, goal_dim)                          # buffers, log_prob and nll; the layers are replaced below
        n = GRID_H * GRID_W
        del self.ctx, self.trunk
        self.cur = nn.Linear(feat_dim + 2, d); self.tgt = nn.Linear(feat_dim, d)
        self.pos = nn.Parameter(torch.randn(1, n, d) * 0.02); self.view = nn.Parameter(torch.randn(1, 2, d) * 0.02); self.read = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.goal = nn.Sequential(nn.Linear(goal_dim, d), nn.GELU(), nn.Linear(d, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, drop, "gelu", batch_first=True, norm_first=True), layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.logit = nn.Linear(d, self.M); self.offset = nn.Linear(d, self.M * self.T * 2); self.logsig = nn.Linear(d, self.M)
        nn.init.zeros_(self.offset.weight); nn.init.zeros_(self.offset.bias)

    def forward(self, feat, feat_goal, depth_grid, height_grid, goal):
        c = torch.cat([feat, torch.log1p(depth_grid)[:, None], height_grid[:, None]], 1).flatten(2).transpose(1, 2)
        g = self.goal(goal)[:, None]
        x = torch.cat([self.read + g, g, self.cur(c) + self.pos + self.view[:, :1], self.tgt(feat_goal.flatten(2).transpose(1, 2)) + self.pos + self.view[:, 1:]], 1)
        h = self.norm(self.enc(x)[:, 0]).float()
        return self.logit(h), self.anchors[None] + self.offset(h).view(-1, self.M, self.T, 2), self.logsig(h).clamp(-4, 1)
