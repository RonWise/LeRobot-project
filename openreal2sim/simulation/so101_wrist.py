"""Simulation-only wrist mount and moving jaw rendering for the course SO-101."""
from pathlib import Path
import hashlib
import json
import math

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ("lelab", "training", "video")


def configure_wrist(sim, profile=None):
    """Resolve the effective profile on a scene copy. Return the visual offset in degrees.

    Unlabelled course scenes inherit LeLab. An explicit historical camera or a
    user-calibrated sensor is never treated as the default training template.
    """
    if profile is None:
        profile = sim.get("so101_wrist_profile")
    if profile is not None and profile not in PROFILES:
        raise ValueError(f"Unknown SO-101 wrist profile {profile!r}")
    sensor = (sim.get("sensor_configs") or {}).get("wrist_camera")
    if not isinstance(sensor, dict):
        if profile is not None:
            raise ValueError("Missing wrist camera")
        return 0.
    robot = ROOT / "configs/robot"
    training = json.loads((robot / "profile.json").read_text())["evidence"]["scene_snapshot"]
    template = training["simulation"]["sensor_configs"]["wrist_camera"]
    # The legacy tabletop uses square images. Preserve its tensor shape and
    # project the complete calibrated frame into that pixel grid.
    if sensor.get("width") == sensor.get("height") == 256:
        scaled = [[entry * factor for entry in row] for row, factor in
                  zip(template["intrinsic"], (256/640, 256/480, 1))]
        template = dict(template, width=256, height=256, intrinsic=scaled)
        if sensor == {"width": 256, "height": 256}:
            sensor = template
    fits = {key: json.loads((ROOT / f"configs/day03/wrist_{key}.json").read_text())
            for key in ("lelab", "video")}
    poses = {"training": template["pose"], **{key: fit["pose"] for key, fit in fits.items()}}
    # Laboratory overrides may carry NumPy matrices or a SAPIEN pose.
    current = next((name for name, pose in poses.items() if np.array_equal(sensor.get("pose"), pose)), None)
    if (current is None or sensor.keys() != template.keys()
            or any(not np.array_equal(sensor[k], template[k]) for k in template if k != "pose")):
        if profile is not None:
            raise ValueError("Incompatible wrist camera for the SO-101 profile")
        return 0.
    profile = profile or ("lelab" if current == "training" else current)
    offset = 0.
    if profile != "training":
        fit = fits[profile]
        pose = fit["pose"]
        offset = float(fit.get("jaw_visual_deg", 0.))
        if (fit["parent_frame"] != "gripper_link" or fit["hardware_deployment_qualified"] is not False
                or len(pose) != 7 or not all(map(math.isfinite, pose))
                or abs(math.hypot(*pose[3:]) - 1.) > 1e-6 or not -10 <= offset <= 0):
            raise ValueError("Invalid simulation wrist fit")
        for path, key in [(robot / "wrist.json", "intrinsics_sha256"),
                          (ROOT / "assets/robots/so101/so101.urdf", "urdf_sha256")]:
            if hashlib.sha256(path.read_bytes()).hexdigest() != fit[key]:
                raise ValueError(f"Changed wrist reference input: {path}")
    sim["sensor_configs"] = dict(sim["sensor_configs"], wrist_camera=dict(sensor, pose=poses[profile]))
    sim["so101_wrist_profile"] = profile
    return offset


def rotate_jaw_visual(robot, degrees):
    """Rotate the mesh around the local joint Z before SAPIEN builds its render group."""
    import sapien
    half = math.radians(degrees) / 2
    rotation = sapien.Pose(q=[math.cos(half), 0., 0., math.sin(half)])
    for link in robot.links_map["moving_jaw_so101_v1_link"]._objs:
        entity = link.entity
        old = entity.find_component_by_type(sapien.render.RenderBodyComponent)
        if old is None or not old.render_shapes:
            raise RuntimeError("Missing SO-101 moving jaw visual")
        # Attached render shapes cannot be repositioned. Clone the visuals
        # only, keeping the articulation, collision shapes and qpos intact.
        body = sapien.render.RenderBodyComponent()
        body.name = old.name
        body.visibility = old.visibility
        body.shading_mode = old.shading_mode
        for shape in old.render_shapes:
            copy = shape.clone()
            copy.local_pose = rotation * shape.local_pose
            body.attach(copy)
        entity.remove_component(old)
        entity.add_component(body)
