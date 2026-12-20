"""Build a standalone tabletop for ManiSkill/MPlib in the SO101 base frame."""
import argparse
import json
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from openreal2sim.learning.so101.lab_toolkit.calibration import AXES, camera, digest, rigid
from openreal2sim.learning.so101.lab_toolkit.export import mat2quat
from openreal2sim.learning.so101.lab_toolkit.geometry_reuse import convert_camera_pose
from . import vision

BASE = [0., 0., 0., 1., 0., 0., 0.]
SIZES = {"blue_cube": .040, "red_plate": .155}
ARCHIVE = Path("configs/robot/archive_camera.json")
TABLE_PROFILE = Path("configs/day03/mplib90.json")
SLAB = Path("assets/scenes/so101_tabletop/simulation/table.glb")


def box_mesh(lo, hi):
    """Resize the versioned eight-vertex GLB box. Preserve face indices and vertex colours."""
    raw = SLAB.read_bytes()
    magic, version, length, size, kind = struct.unpack_from("<4sIII4s", raw)
    if (magic, version, length, kind) != (b"glTF", 2, len(raw), b"JSON"):
        raise ValueError("Invalid GLB template")
    obj = json.loads(raw[20:20+size])
    binary = bytearray(raw[20+size:])
    mesh, = obj["meshes"]
    pos = obj["accessors"][mesh["primitives"][0]["attributes"]["POSITION"]]
    buf = obj["bufferViews"][pos["bufferView"]]
    if (pos["componentType"], pos["type"], pos["count"], buf["byteLength"], binary[4:8]) != (
            5126, "VEC3", 8, 96, b"BIN\x00"):
        raise ValueError("Expected packed float32 positions in reference box")
    vertices = np.frombuffer(binary, "<f4", 24, 8 + buf["byteOffset"] + pos.get("byteOffset", 0)).reshape(8, 3)
    if not np.all(np.isclose(vertices, pos["min"]) | np.isclose(vertices, pos["max"])):
        raise ValueError("Reference mesh is not a box")
    vertices[:] = np.where(np.isclose(vertices, pos["min"]), lo, hi)
    pos.update(min=vertices.min(0).tolist(), max=vertices.max(0).tolist())
    mesh["extras"]["extents"] = (hi-lo).tolist()
    meta = json.dumps(obj).encode()
    meta += b" " * (-len(meta) % 4)
    header = struct.pack("<4sIII4s", magic, version, 20+len(meta)+len(binary), len(meta), kind)
    return header + meta + binary


def yaw(quat):
    w, x, y, z = quat
    if not np.allclose([x, y, np.linalg.norm(quat)], [0, 0, 1]):
        raise ValueError("Only a horizontal tabletop is supported")
    return 2 * np.arctan2(z, w)


def rebase(sim, original):
    base = sim["robot_base_pose"]
    angle = yaw(base[3:])
    transform = np.eye(4)
    transform[:3, :3] = Rotation.from_euler("z", -angle).as_matrix()
    transform[:3, 3] = -transform[:3, :3] @ base[:3]
    pose = transform @ rigid(original["world_from_camera"])
    cam = dict(original, world_from_camera=pose.tolist(), table_z=0., base=BASE, type="archive_rebased")
    objects = {}
    for key, obj in sim["object_placements"].items():
        xy = transform[:2, :2] @ (np.array(obj["position"][:2]) - base[:2])
        objects[key] = dict(xy=xy.tolist(), yaw=float(yaw(obj["orientation"])-angle))
    return cam, objects


@lru_cache(maxsize=1)
def base_footprints():
    """Conservative XY projections of the fixed link's URDF collision meshes."""
    path = Path("assets/robots/so101/so101.urdf")
    polygons = []
    for shape in ET.parse(path).findall("./link[@name='base_link']/collision"):
        mesh = shape.find("geometry/mesh")
        origin = shape.find("origin")
        with (path.parent/mesh.attrib["filename"]).open() as stream:
            vertices = np.array([line.split()[1:4] for line in stream if line.startswith("v ")], float)
        xyz = np.fromstring(origin.attrib["xyz"], sep=" ")
        rpy = np.fromstring(origin.attrib["rpy"], sep=" ")
        points = Rotation.from_euler("xyz", rpy).apply(vertices) + xyz
        polygons.append(cv2.convexHull(points[:,:2].astype("f")))
    if not polygons:
        raise ValueError("Missing base_link collision geometry")
    return polygons


def default_table_mm(profile=None):
    """Lab workspace in base_link, followed by the depth below z=0."""
    if profile is None:
        profile = vision.read(TABLE_PROFILE)
    ref = profile["reference"]
    return [*ref["table_bounds_mm"], ref["table_thickness_mm"]]


def check_bounds(bounds_mm, thickness_mm, objects):
    x, y, X, Y, depth = np.array([*bounds_mm, thickness_mm], float) / 1000
    if not (-5 <= x <= 0 < X <= 5 and -5 <= y < 0 < Y <= 5 and 0 < depth <= .5):
        raise ValueError("Table must contain the base. Check millimetres and axis order")
    lo, hi = np.array([x, y, -depth]), np.array([X, Y, 0.])
    check_objects(objects, lo, hi)
    return lo, hi


def check_objects(objects, lo=None, hi=None):
    """Object footprints in base_link, optionally against the modelled tabletop."""
    if set(objects) != set(SIZES):
        raise ValueError("Expected blue_cube and red_plate")
    contours = []
    for key, side in SIZES.items():
        xy = np.asarray(objects[key]["xy"], float)
        a = float(objects[key]["yaw"])
        radius = (abs(np.cos(a)) + abs(np.sin(a))) * side / 2
        if xy.shape != (2,) or not np.isfinite(np.r_[xy, a]).all():
            raise ValueError("Invalid object pose")
        if lo is not None and (np.any(xy-radius < lo[:2]) or np.any(xy+radius > hi[:2])):
            raise ValueError(f"{key} extends beyond tabletop")
        square = cv2.boxPoints((tuple(xy), (side,side), float(np.degrees(a))))
        if any(cv2.intersectConvexConvex(square, base)[0] > 0 for base in base_footprints()):
            raise ValueError(f"{key} intersects base_link footprint")
        contours.append(square)
    if cv2.intersectConvexConvex(*contours)[0] > 0:
        raise ValueError("Cube and plate overlap")
    if np.linalg.norm(np.subtract(*(objects[k]["xy"] for k in SIZES))) < .108:
        raise ValueError("Cube and plate are too close for this initial layout")


def scene_metadata(cam, lo, hi, glb):
    K = np.asarray(cam["K"], float)
    T = rigid(cam["world_from_camera"])
    eye, rot = T[:3, 3], T[:3, :3]
    if eye[2] <= 0 or rot[2, 2] >= 0:
        raise ValueError("Front camera must look down at the table")
    ros = convert_camera_pose(T, "cv", "ros")
    w, h = cam["size_wh"]
    return dict(background=dict(registered=glb, collision=glb),
                groundplane_in_sim=dict(point=[0, 0, 0], normal=[0, 0, 1]),
                groundplane_in_cam=dict(point=(-rot.T @ eye).tolist(), normal=rot[2].tolist()),
                aabb=dict(scene_min=lo.tolist(), scene_max=hi.tolist()), objects={},
                camera=dict(width=w, height=h, fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
                            camera_opencv_to_world=T.tolist(), camera_position=eye.tolist(),
                            camera_heading_wxyz=mat2quat(ros[:3, :3]).tolist()))


def reference_photo(image, intrinsics, session):
    k = vision.read(intrinsics)
    identity = (k.get("capture_mode") or {}).get("device_identity")
    if session:
        device = Path(vision.read(session/"config.json")["cameras"]["front"]["index_or_path"]).name
        if identity and identity != device:
            raise ValueError("Intrinsics belong to a different camera")
        identity = device
    return dict(image_sha256=digest(image), size_wh=k["size_wh"],
                intrinsics_sha256=digest(intrinsics), camera=identity)


def checked_pairs(data, image, intrinsics, session):
    if image:
        if not isinstance(data, dict) or data.get("source") != reference_photo(image, intrinsics, session):
            raise ValueError("Landmarks do not match this photo, camera or intrinsics. Recheck on the current photo.")
    return data["pairs"] if isinstance(data, dict) else data


def shifted_camera(cam, angle_deg, right_mm):
    """Simulated perturbation in the original optical frame, leaving the table and arm fixed."""
    if not np.isfinite([angle_deg, right_mm]).all():
        raise ValueError("Invalid simulated camera shift")
    delta = np.eye(4)
    delta[:3, :3] = Rotation.from_euler("y", angle_deg, degrees=True).as_matrix()
    delta[0, 3] = right_mm / 1000.
    return dict(cam, type="synthetic_shift", rotation_y_deg=angle_deg, right_mm=right_mm,
                world_from_camera=(rigid(cam["world_from_camera"]) @ delta).tolist())


def wrist_config(intrinsics, pose):
    k, p = map(vision.read, (intrinsics, pose))
    if (k.get("kind") != "intrinsics" or k.get("numerical_checks_passed") is not True
            or p.get("kind") != "wrist" or p.get("numerical_checks_passed") is not True
            or p.get("parent_frame") != "gripper_link" or p.get("optical_axes") != AXES
            or p.get("intrinsics_sha256") != digest(intrinsics)):
        raise ValueError("Expected validated wrist intrinsics and matching gripper_link pose")
    if p.get("method") == "surveyed_crosses_nominal_fk":
        URDF = Path("assets/robots/so101/so101.urdf")
        PROFILE = Path("configs/robot/profile.json")
        if p.get("urdf_sha256") != digest(URDF) or p.get("profile_sha256") != digest(PROFILE):
            raise ValueError("Wrist estimate belongs to a different arm geometry or profile")
    wk, _ = camera(k)
    w, h = k["size_wh"]
    if any(type(x) is not int or x <= 0 for x in (w, h)):
        raise ValueError("Invalid wrist resolution")
    tw = convert_camera_pose(rigid(p["T_parent_optical"]), "cv", "ros")
    sensor = dict(width=w, height=h, intrinsic=wk.tolist(), fov=None,
                  pose=np.r_[tw[:3, 3], mat2quat(tw[:3, :3])].tolist())
    return sensor, p.get("method", "measured")


def build(args):
    out = args.output
    if out.parent != Path("outputs") or out.name in ("", "..") or out.exists():
        raise ValueError("Use a new outputs/<name> directory for the container scene loader")
    cfg = yaml.safe_load(Path(vision.DEFAULT).read_text())
    section = cfg["local"][vision.KEY]
    sim = section["simulation"]
    cam, objects = rebase(sim, vision.read(ARCHIVE))
    if args.view_shift is not None:
        if not args.template or args.points or args.wrist:
            raise ValueError("--view-shift requires an uncalibrated simulation template")
        cam = shifted_camera(cam, *args.view_shift)
    sources = [Path(vision.DEFAULT), SLAB, ARCHIVE]
    overlay = None
    if args.points:
        sources.extend([args.intrinsics, args.points])
        k = vision.read(args.intrinsics)
        if not k.get("numerical_checks_passed", True):
            raise ValueError("Intrinsics failed validation")
        pairs = checked_pairs(vision.read(args.points), args.image, args.intrinsics, args.session)
        cam = vision.calibrate(k, BASE, pairs)
    if args.image:
        if not args.points:
            raise ValueError("An image requires measured --points in base_link")
        sources.append(args.image)
        frame = cv2.imread(str(args.image))
        objects = vision.detect(cam, frame)
        overlay = cv2.undistort(frame, np.array(cam["K"]), np.array(cam["distortion"]))
        for obj in objects.values():
            cv2.polylines(overlay, [np.array(obj["pixels"], np.int32)], True, (0, 255, 255), 2)
        for v, color in zip(np.eye(3), ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
            a, b = np.rint(vision.project(cam, np.array([v*0, v*.075]))).astype(int)
            cv2.arrowedLine(overlay, a, b, color, 3)
    elif args.objects:
        sources.append(args.objects)
        objects = {k: dict(xy=(np.asarray(v["xy_mm"], float)/1000).tolist(),
                           yaw=float(np.deg2rad(v["yaw_deg"]))) for k, v in vision.read(args.objects).items()}
    bounds, thickness = args.bounds_mm, args.thickness_mm
    if bounds is None or thickness is None:
        # Keep the original synthetic template independent of the lab setup.
        if args.template:
            defaults = [-60, -400, 520, 400, 25.]
        else:
            defaults = default_table_mm()
            sources.append(TABLE_PROFILE)
        if bounds is None:
            bounds = defaults[:4]
        if thickness is None:
            thickness = defaults[4]
    lo, hi = check_bounds(bounds, thickness, objects)
    path = out / "simulation"
    metadata = scene_metadata(cam, lo, hi, f"/app/{path}/table.glb")
    T = np.array(cam["world_from_camera"])
    sim.update(scene_json_path=str(path/"scene.json"), robot_base_pose=BASE, bg_collision_mesh="table.glb",
               render_camera_eye=T[:3, 3].tolist(), render_camera_target=(T[:3, 3]+.7*T[:3, 2]).tolist())
    w, h = cam["size_wh"]
    sim["cameras_config"]["base_camera"].update(width=w, height=h)
    if args.wrist:
        sources.extend(args.wrist)
        sensor, wrist_method = wrist_config(*args.wrist)
        sim["sensor_configs"]["wrist_camera"].update(sensor)
    else:
        from openreal2sim.simulation.so101_wrist import configure_wrist
        configure_wrist(sim)
        wrist_method = sim.get("so101_wrist_profile", "custom")
    for name, result in objects.items():
        a = result["yaw"]/2
        sim["object_placements"][name].update(position=result["xy"]+[0.],
            orientation=[float(np.cos(a)), 0., 0., float(np.sin(a))])
    # Keep the training release point for a pure frame change. The live planner
    # normally biases the drop towards the base when the plate is far away.
    if args.release == "near" or (args.release is None and not args.template):
        offset = vision.release_offset(objects["red_plate"]["xy"], BASE)
    else:
        offset = [0., 0.]
    section["release_offset_xy_m"] = offset
    if args.transport_yaw_deg is not None:
        if args.transport_yaw_deg not in section["expert"]["transport_yaw_candidates_deg"]:
            raise ValueError("Select one of the original transport yaw candidates")
        section["expert"]["transport_yaw_candidates_deg"] = [args.transport_yaw_deg]
    if args.session:
        from openreal2sim.learning.so101.lab_deployment import cli
        root = Path.cwd()
        c = cli.preflight(root, args.session.resolve())["config"]
        b = cli.mapping(root, c)
        limits = cli.joint_envelope(b, c, cli.robot_ranges(root, b))
        q = np.array(sim["robot_init_qpos"])
        if np.any((q < limits[:, 0]) | (q > limits[:, 1])):
            raise ValueError("Initial pose outside session envelope")
        section.setdefault("expert", {})["joint_limits_rad"] = limits.tolist()
        sources.extend([args.session/"config.json", Path("configs/robot/profile.json")])
    report = dict(frame="base_link", units="m, rad", table_bounds_mm=bounds, thickness_mm=thickness,
                  transport_yaw_deg=args.transport_yaw_deg, release_offset_xy_m=offset, front=cam["type"], withheld_mm=cam.get("errors_mm", [])[-2:],
                  wrist=wrist_method, hardware_deployment_qualified=False,
                  objects="template" if args.template else ("photo" if args.image else "manual"),
                  sha256={str(p):digest(p) for p in sources})
    files = {"camera.json":cam, "objects.json":objects, "report.json":report, "simulation/scene.json":metadata}
    encoded = {k:json.dumps(v, indent=2, allow_nan=False) for k,v in files.items()}
    encoded["scene.yaml"] = yaml.safe_dump(cfg, sort_keys=False)
    mesh = box_mesh(lo, hi)
    out.mkdir(exist_ok=False, parents=True)
    path.mkdir()
    (path/"table.glb").write_bytes(mesh)
    for k, v in encoded.items():
        (out/k).write_text(v+"\n")
    if overlay is not None and not cv2.imwrite(str(out/"overlay.png"), overlay):
        raise IOError(out)
    print(out/"scene.yaml", report["objects"], report["front"], report["withheld_mm"])


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--template", action="store_true", help="Training layout rebased to base_link")
    source.add_argument("--objects", type=Path, help="Base-relative xy_mm and yaw_deg per object")
    source.add_argument("--image", type=Path, help="Original front photo at the calibration resolution")
    p.add_argument("--view-shift", nargs=2, type=float, metavar=("ROTATE_Y_DEG", "RIGHT_MM"),
                   help="Simulate a front-camera shift in its optical frame on --template only")
    p.add_argument("--bounds-mm", type=float, nargs=4, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                   help="Override the lab workspace or the synthetic template bounds")
    p.add_argument("--thickness-mm", type=float, help="Override the thickness below the tabletop")
    p.add_argument("--points", type=Path, help="Surveyed pairs, last two excluded from solvePnP")
    p.add_argument("--intrinsics", type=Path, default=Path("configs/robot/lifecam.json"))
    p.add_argument("--wrist", nargs=2, type=Path, metavar=("INTRINSICS", "POSE"))
    p.add_argument("--release", choices=("centre", "near"))
    p.add_argument("--transport-yaw-deg", type=float, help="Test one MPlib carry candidate in simulation")
    p.add_argument("--session", type=Path)
    p.add_argument("--output", type=Path, required=True)
    return p


if __name__ == "__main__":
    build(parser().parse_args())
