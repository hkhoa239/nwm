"""Unit tests for geometry (Prop. 2, Lemma 5.1) and metric equivalence with NWM's evo-based evaluation."""
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trnwm import geometry as G  # noqa: E402
from trnwm.metrics import nwm_ate_rpe  # noqa: E402

torch.manual_seed(0)


def test_group_action_composition():
    """Prop. 2a: tau_{d2} o tau_{d1} == tau_{d1 (+) d2}, tau_0 == id."""
    X = torch.randn(4, 500, 3) * 5
    d1 = torch.tensor([[1.0, 0.3, 0.4]] * 4)
    d2 = torch.tensor([[0.5, -0.2, -0.9]] * 4)
    a = G.transform_points(G.transform_points(X, d1), d2)
    b = G.transform_points(X, G.se2_compose(d1, d2))
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(G.transform_points(X, torch.zeros(4, 3)), X)
    inv = G.se2_compose(d1, G.se2_inverse(d1))
    assert torch.allclose(inv, torch.zeros_like(inv), atol=1e-6)


def test_lift_project_roundtrip():
    B, H, W = 2, 12, 16
    K = torch.tensor([[0.8, 1.07, 0.5, 0.5]] * B)
    h, p = torch.tensor([0.5, 1.2]), torch.tensor([0.1, -0.05])
    depth = torch.rand(B, H, W) * 8 + 1
    Xb, valid = G.lift(depth, K, h, p)
    u, v, z = G.project(Xb.reshape(B, -1, 3), K, h, p, H, W)
    uu, vv = torch.meshgrid(torch.arange(W), torch.arange(H), indexing="xy")
    assert torch.allclose(u.reshape(B, H, W), uu.float()[None] + 0.5, atol=1e-3)
    assert torch.allclose(v.reshape(B, H, W), vv.float()[None] + 0.5, atol=1e-3)
    assert torch.allclose(z.reshape(B, H, W), depth, atol=1e-4)


def test_identity_transport_reproduces_source():
    B, C = 2, 8
    K = torch.tensor([[0.8, 1.07, 0.5, 0.5]] * B)
    h, p = torch.tensor([0.5, 0.5]), torch.tensor([0.0, 0.0])
    feat = torch.randn(B, C, 12, 16)
    depth = torch.full((B, 48, 64), 5.0)
    Fo, M, D = G.transport(feat, depth, K, h, p, torch.zeros(B, 3), K, h, p, (12, 16))
    assert M.min() > 0.99, M.min()
    # splatting averages the 4x4 sub-samples of each cell, which equals average-pooling the bilinear upsample
    ref = torch.nn.functional.avg_pool2d(torch.nn.functional.interpolate(feat, size=(48, 64), mode="bilinear", align_corners=False), 4)
    assert torch.allclose(Fo, ref, atol=1e-4)
    assert torch.allclose(D, torch.full_like(D, 5.0), atol=1e-4)


def test_rotation_non_covisible_fraction_lemma_5_1():
    """Lemma 5.1: for pure yaw, uncovered fraction of the horizon row = [tan(b/2)-tan(b/2-|d|)]/(2 tan(b/2))."""
    B, Hh, Wd = 1, 48, 256
    beta = math.radians(90.0)
    fx = 0.5 / math.tan(beta / 2)
    K = torch.tensor([[fx, fx * Wd / Hh, 0.5, 0.5]])
    h, p = torch.tensor([0.5]), torch.tensor([0.0])
    depth = torch.full((B, Hh, Wd), 10.0)
    feat = torch.randn(B, 4, Hh, Wd)
    for deg in (10.0, 30.0):
        d = math.radians(deg)
        # like the real model, splat a dense source (48x256 points) into a 4x coarser target grid
        _, M, _ = G.transport(feat, depth, K, h, p, torch.tensor([[0.0, 0.0, d]]), K, h, p, (Hh // 4, Wd // 4))
        row = M[0, Hh // 8]
        frac = float((row < 0.5).float().mean())
        theory = (math.tan(beta / 2) - math.tan(beta / 2 - d)) / (2 * math.tan(beta / 2))
        assert abs(frac - theory) < 0.02, (deg, frac, theory)


def test_metrics_match_evo():
    from evo.core import metrics, sync
    from evo.core.trajectory import PoseTrajectory3D
    import evo.main_ape as main_ape
    import evo.main_rpe as main_rpe
    from evo.core.metrics import PoseRelation
    from evo.core.units import Unit

    rng = np.random.default_rng(0)
    for _ in range(5):
        g = np.cumsum(rng.normal(size=(8, 2)), 0)
        p = g + rng.normal(scale=0.5, size=(8, 2))

        def traj(a):
            xyz = np.zeros((8, 3)); xyz[:, :2] = a
            q = np.zeros((8, 4)); q[:, -1] = 1  # NWM's (buggy-looking but harmless) identity quaternion
            return PoseTrajectory3D(positions_xyz=xyz, orientations_quat_wxyz=q, timestamps=np.arange(8, dtype=float))

        tr, tp = sync.associate_trajectories(traj(g), traj(p))
        ate = main_ape.ape(tr, tp, PoseRelation.translation_part, align=False, correct_scale=False).stats["rmse"]
        rpe = main_rpe.rpe(tr, tp, PoseRelation.translation_part, align=False, correct_scale=False,
                           delta=1.0, delta_unit=Unit.frames, rel_delta_tol=0.1).stats["rmse"]
        a2, r2 = nwm_ate_rpe(p, g)
        assert abs(ate - a2) < 1e-6 and abs(rpe - r2) < 1e-6, (ate, a2, rpe, r2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
