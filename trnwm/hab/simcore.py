"""Minimal habitat-sim wrapper with InJePA's Clean150 settings (external/injepa_clean150/evaluation_settings.json).
Runs in the vln-sim environment (habitat-sim 0.3.3; InJePA used 0.2.4 -- a recorded deviation)."""
import os
from pathlib import Path

import habitat_sim
import numpy as np
from habitat_sim.utils.common import quat_from_coeffs

MP3D = Path((os.environ.get("TRNWM_VLN", "/mnt/data1/vln") + "/data/scene_datasets/mp3d"))
CLEAN150 = Path((os.environ.get("TRNWM_ROOT", "/mnt/data1/latent_nav") + "/external/injepa_clean150/clean150_tasks.json"))
W, H, HFOV, CAM_Y = 640, 480, 79.0, 1.25
AGENT_H, AGENT_R = 1.5, 0.1
FWD, TURN = 0.25, 15.0
ACTIONS = ("move_forward", "turn_left", "turn_right")


class HabSim:
    def __init__(self, scene, gpu=0, depth=False):
        sc = habitat_sim.SimulatorConfiguration()
        sc.scene_id = str(MP3D / scene / f"{scene}.glb"); sc.gpu_device_id = gpu; sc.enable_physics = False
        sc.allow_sliding = True
        rgb = habitat_sim.CameraSensorSpec(); rgb.uuid = "rgb"; rgb.sensor_type = habitat_sim.SensorType.COLOR
        rgb.resolution = [H, W]; rgb.position = [0.0, CAM_Y, 0.0]; rgb.hfov = HFOV
        sensors = [rgb]
        if depth:                                   # task construction / calibration only, never an agent input
            dep = habitat_sim.CameraSensorSpec(); dep.uuid = "depth"; dep.sensor_type = habitat_sim.SensorType.DEPTH
            dep.resolution = [H, W]; dep.position = [0.0, CAM_Y, 0.0]; dep.hfov = HFOV
            sensors.append(dep)
        ag = habitat_sim.agent.AgentConfiguration(height=AGENT_H, radius=AGENT_R, sensor_specifications=sensors)
        ag.action_space = {
            "move_forward": habitat_sim.agent.ActionSpec("move_forward", habitat_sim.agent.ActuationSpec(amount=FWD)),
            "turn_left": habitat_sim.agent.ActionSpec("turn_left", habitat_sim.agent.ActuationSpec(amount=TURN)),
            "turn_right": habitat_sim.agent.ActionSpec("turn_right", habitat_sim.agent.ActuationSpec(amount=TURN))}
        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(sc, [ag]))
        self.agent = self.sim.get_agent(0)

    def reset(self, pos, rot_xyzw):
        st = habitat_sim.AgentState(); st.position = np.array(pos, dtype=np.float32); st.rotation = quat_from_coeffs(rot_xyzw)
        self.agent.set_state(st, reset_sensors=True)
        return self.obs()

    def obs(self):
        return self.sim.get_sensor_observations()["rgb"][..., :3].copy()

    def step(self, action):
        return self.sim.step(action)["rgb"][..., :3].copy()

    def render_at(self, pos, rot_xyzw):
        """Goal image: render at a pose without disturbing the episode (state is restored)."""
        keep = self.agent.get_state()
        img = self.reset(pos, rot_xyzw)
        self.agent.set_state(keep, reset_sensors=True)
        return img

    def depth(self):
        return self.sim.get_sensor_observations()["depth"].copy()

    def position(self):
        return self.agent.get_state().position

    def yaw(self):
        """Heading about the up axis (rad), 0 = facing -z (habitat forward)."""
        q = self.agent.get_state().rotation
        fwd = habitat_sim.utils.common.quat_rotate_vector(q, np.array([0, 0, -1.0]))
        return float(np.arctan2(-fwd[0], -fwd[2]))

    def close(self):
        self.sim.close()


def geodesic(sim, a, b):
    p = habitat_sim.ShortestPath(); p.requested_start = np.array(a, dtype=np.float32); p.requested_end = np.array(b, dtype=np.float32)
    return float(p.geodesic_distance) if sim.pathfinder.find_path(p) else float("inf")


def yaw_quat(yaw):
    """Rotation about +y by yaw (rad) as xyzw; yaw 0 faces -z."""
    return [0.0, float(np.sin(yaw / 2)), 0.0, float(np.cos(yaw / 2))]


def facing(src, dst):
    """Yaw that makes the agent at src face dst (horizontal)."""
    d = np.asarray(dst, float) - np.asarray(src, float)
    return float(np.arctan2(-d[0], -d[2]))
