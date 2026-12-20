"""One episode origin for SO-101 policies and planner demonstrations."""
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
PROFILE = ROOT / "configs/day03/mplib90.json"
# Day 2 programmed returns, independently recorded by MPlib and S.
TARGET_TICKS = (2096, 1387, 2548, 1990, 2049, 2050)


def sim_home():
    profile = json.loads(PROFILE.read_text())
    models = json.loads((ROOT / "configs/robot/models.json").read_text())
    training = models["training_homes"][models["models"]["S"]["training_home"]]
    home = np.asarray(profile["home_s_rad"], dtype=float)
    if home.shape != (6,) or not np.isfinite(home).all():
        raise ValueError("Invalid Day 2 HOME")
    np.testing.assert_allclose([home], training["qpos_rad"], rtol=0, atol=1e-7)
    return home.tolist()


def set_sim_home(simulation):
    simulation.update(robot_init_qpos=sim_home(), robot_init_qpos_noise=0.)


def verify_sim_home(measured):
    # Check the simulator readback itself, before the first image goes to the policy.
    np.testing.assert_array_equal(np.asarray(measured, np.float32), np.asarray(sim_home(), np.float32))
