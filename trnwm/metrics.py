"""Trajectory metrics.

`nwm_ate_rpe` reproduces external/nwm/planning_eval.py exactly: evo APE/RPE on positions only,
identity orientations, align=False, correct_scale=False, RPE delta = 1 frame, positions in NWM
step units (metres / metric_waypoint_spacing). Heading never enters these legacy metrics, so we
also report metric endpoint error and heading error.
"""
import numpy as np


def nwm_ate_rpe(pred_steps, gt_steps):
    """pred_steps, gt_steps: (T,2) positions (step units), excluding the origin. Returns (ATE, RPE_trans)."""
    p, g = np.asarray(pred_steps, float), np.asarray(gt_steps, float)
    ate = float(np.sqrt(np.mean(np.sum((p - g) ** 2, -1))))
    dp, dg = np.diff(p, axis=0), np.diff(g, axis=0)
    rpe = float(np.sqrt(np.mean(np.sum((dp - dg) ** 2, -1))))
    return ate, rpe


def metric_errors(pred_xy, pred_yaw_end, gt_xy, gt_yaw_end):
    """Metric ATE (m), final position error (m), final heading error (deg)."""
    p, g = np.asarray(pred_xy, float), np.asarray(gt_xy, float)
    ate_m = float(np.sqrt(np.mean(np.sum((p - g) ** 2, -1))))
    fde_m = float(np.linalg.norm(p[-1] - g[-1]))
    dy = np.arctan2(np.sin(pred_yaw_end - gt_yaw_end), np.cos(pred_yaw_end - gt_yaw_end))
    return ate_m, fde_m, float(abs(np.degrees(dy)))
