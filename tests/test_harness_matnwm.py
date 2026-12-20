"""The harness's re-implemented action helpers must equal RAE-NWM's misc.py (released code) exactly."""
import importlib
import os
import sys

import numpy as np
import torch

from trnwm import harness_matnwm as H


def _rae_misc():
    cwd = os.getcwd()
    os.chdir(H.RAE)                      # misc.py reads config/data_config.yaml relative to the CWD at import
    sys.path.insert(0, str(H.RAE))
    try:
        return importlib.import_module("misc")
    finally:
        os.chdir(cwd)


def test_helpers_match_raenwm():
    m = _rae_misc()
    st = H.action_stats()
    g = torch.Generator().manual_seed(0)
    for col in H.COLUMNS:
        mu, sig = H.mu_sigma(col)
        ctrl = torch.randn(50, 3, 3, generator=g) * sig + mu
        d = torch.nn.functional.interpolate(ctrl[..., :2].permute(0, 2, 1), size=8, mode="linear", align_corners=True).permute(0, 2, 1)
        assert torch.allclose(H.unnormalize_data(d, st), m.unnormalize_data(d, st))
        u = m.unnormalize_data(d, st)
        assert torch.allclose(H.calculate_delta_yaw(u), m.calculate_delta_yaw(u))
        pos, yaw = H.ctrl_to_plan(ctrl, st)
        assert torch.allclose(pos, m.get_action_torch(d, st), atol=1e-5)
        ref_yaw = torch.cat((d, m.calculate_delta_yaw(u)), -1)[:, :, -1].sum(1) + ctrl[:, -1, 2] * np.pi
        assert torch.allclose(yaw, ref_yaw, atol=1e-5)


def test_sacson_cal_speed():
    mu, _ = H.mu_sigma("sacson_cal")
    pos, _ = H.ctrl_to_plan(mu.expand(1, 3, 3).clone(), H.action_stats())
    assert abs(float(pos[0, -1, 0]) / 8 - H.V0_SACSON_CAL) < 1e-4      # straight line at 0.896 step units / step
