"""Fisheye model: project/unproject are inverses; rectification maps the virtual pinhole centre to the principal point."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from trnwm.camera import Fisheye, rectify_maps


def test_fisheye_roundtrip():
    for k1 in (-0.15, 0.0, 0.1):
        fe = Fisheye(256.0, k1, 321.0, 238.0, 640, 480)
        rng = np.random.default_rng(0)
        th = rng.uniform(0, np.radians(80), 500); ph = rng.uniform(-np.pi, np.pi, 500)
        b = np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1)
        b2 = fe.unproject(fe.project(b))
        assert np.abs(b - b2).max() < 1e-6, k1


def test_rectify_centre():
    fe = Fisheye(256.0, -0.05, 321.0, 238.0, 640, 480)
    mx, my, K = rectify_maps(fe, 640, 480, 100)
    # pixel centres straddling the virtual image centre map to the principal point (minus the 0.5 pixel convention)
    c = np.array([mx[239:241, 319:321].mean(), my[239:241, 319:321].mean()]) + 0.5
    assert np.abs(c - [321.0, 238.0]).max() < 0.5, c
    assert abs(K[0] - 0.5 / np.tan(np.radians(50))) < 1e-9


if __name__ == "__main__":
    test_fisheye_roundtrip(); print("PASS test_fisheye_roundtrip")
    test_rectify_centre(); print("PASS test_rectify_centre")
