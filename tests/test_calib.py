"""Ground-plane mount estimation recovers a known camera height and pitch."""
import sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trnwm import geometry as G
from trnwm.prepare import ground_plane_mount


def test_mount_recovery():
    for h, phi in [(0.5, 0.15), (1.2, -0.05), (0.3, 0.0)]:
        H, W = 120, 160
        K = torch.tensor([[0.7, 0.93, 0.5, 0.5]])
        # depth of the ground plane for every ray (rays below the horizon), else far wall at 30 m
        rays = G.pixel_rays(H, W, K, "cpu")[0]                       # camera frame, z=1
        R = G.cam_to_body_rotation(torch.tensor([phi]))[0]
        rb = rays @ R.T                                               # body-frame directions
        t = -h / rb[..., 2]                                           # hit z=0 plane from height h
        depth = torch.where((rb[..., 2] < -1e-3) & (t < 30), t, torch.full_like(t, 30.0))
        pts = rays * depth[..., None]
        r = ground_plane_mount(pts.numpy(), np.ones((H, W), bool))
        assert r is not None and abs(r[0] - h) < 0.02 and abs(r[1] - phi) < 0.01, (h, phi, r)


if __name__ == "__main__":
    test_mount_recovery(); print("PASS test_mount_recovery")
