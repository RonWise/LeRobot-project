"""Validate the calibrated SO-101 scene and plan releases in base_link."""
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
KEY = "lerobot_table_07dec26_image"
SCENE = ROOT / "configs/scenes/s569.yaml"
BASE = [0., 0., 0., 1., 0., 0., 0.]


def check_profile(section):
    """Reject a stale S569 template before creating any GPU environments."""
    from .so101_wrist import configure_wrist
    settings = json.loads((ROOT / "configs/day03/mplib90.json").read_text())
    wrist = json.loads((ROOT / "configs/day03/wrist_lelab.json").read_text())
    sim = section["simulation"].copy()
    if (sim["robot_base_pose"] != BASE or sim["robot_init_qpos"] != settings["home_s_rad"]
            or sim.get("robot_init_qpos_noise") != 0
            or section.get("expert", {}).get("joint_limits_rad") != settings["model_limits_rad"]):
        raise ValueError("Expected LeLab base, HOME and MPlib 90% limits")
    if (sim.get("so101_wrist_profile") != "lelab"
            or sim["sensor_configs"]["wrist_camera"]["pose"] != wrist["pose"]
            or configure_wrist(sim) != wrist["jaw_visual_deg"]):
        raise ValueError("Expected the calibrated LeLab wrist and jaw")


def release_offset(centre, base):
    """Aim within 235 mm of the base if the detected plate permits it."""
    delta = np.subtract(base[:2], centre)
    radius = np.linalg.norm(delta)
    if radius <= 0.235:
        return [0.0, 0.0]
    return (delta * (min(radius - 0.235, 0.035) / radius)).tolist()
