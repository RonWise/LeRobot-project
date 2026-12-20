"""Calibrated RGB localisation of the 40 mm cube and the 155 mm square sheet."""

from itertools import product
import json
from pathlib import Path
import cv2
import numpy as np
import yaml

from openreal2sim.simulation.so101_layouts import release_offset

KEY = "lerobot_table_07dec26_image"
# Use the S training geometry (40 mm collision mesh), independent of viewer overrides.
DEFAULT = "configs/robot/scene_template.yaml"


def read(p):
    return json.loads(Path(p).read_text())


def scene(config=DEFAULT, key=KEY):
    return yaml.safe_load(Path(config).read_text())["local"][key]["simulation"]


def map_base(base, xy):
    yaw = 2 * np.arctan2(base[6], base[3])
    c, s = np.cos(yaw), np.sin(yaw)
    pos = np.array(xy) @ np.array([[c, s], [-s, c]]) + base[:2]
    return np.c_[pos, np.full(len(pos), base[2])]


def project(cam, xyz):
    a = np.array(cam["world_from_camera"])
    p = (np.asarray(xyz) - a[:3, 3]) @ a[:3, :3]
    if np.any(p[..., 2] <= 0):
        raise ValueError("Behind camera")
    uv = p @ np.array(cam["K"]).T
    return uv[..., :2] / uv[..., 2:3]


def intersect(cam, uv, h):
    a = np.array(cam["world_from_camera"])
    vec = (np.r_[uv, 1.0] @ np.linalg.inv(np.array(cam["K"])).T) @ a[:3, :3].T
    if vec[2] >= -1e-5:
        raise ValueError("No visible table intersection")
    return (a[:3, 3] + vec * ((cam["table_z"] + h - a[2, 3]) / vec[2]))[:2]


def calibrate(intrinsics, base, pairs):
    """Use known points in the robot base frame. Reserve the last two for verification."""
    if len(pairs) < 6:
        raise ValueError("Need four points spanning the table plus two withheld points")
    xy = np.array([p["xy_mm"] for p in pairs], float) / 1000
    uv = np.array([p["pixel"] for p in pairs], float)
    if (xy.shape != (len(pairs), 2) or uv.shape != xy.shape
            or len(np.unique(xy, axis=0)) != len(xy) or len(np.unique(uv, axis=0)) != len(uv)
            or np.any(uv < 0) or np.any(uv >= intrinsics["size_wh"])):
        raise ValueError("Provide distinct table points and full-frame pixels within the image")
    obj = map_base(base, xy)
    K = np.array(intrinsics["K"], float)
    dist = np.array(intrinsics["distortion"], float)
    if K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0 or not np.isfinite(dist).all():
        raise ValueError("Invalid camera intrinsics")
    if not np.isfinite(np.c_[xy, uv]).all() or cv2.contourArea(cv2.convexHull(xy[:-2].astype("f"))) < 0.012:
        raise ValueError("Landmarks must span the workspace in metres")
    ok, r, t = cv2.solvePnP(obj[:-2], uv[:-2], K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError("Camera registration failed")
    rot = cv2.Rodrigues(r)[0].T
    mat = np.eye(4)
    mat[:3, :3] = rot
    mat[:3, 3] = (-rot @ t).ravel()
    if mat[2, 3] <= base[2]:
        raise ValueError("Camera below table")
    cam = dict(
        intrinsics,
        world_from_camera=mat.tolist(),
        table_z=base[2],
        base=base,
        type="measured",
        pairs=pairs,
    )
    pixels = cv2.undistortPoints(uv[:, None], K, dist, P=K)[:, 0]
    errors = np.linalg.norm([intersect(cam, u, 0) - p[:2] for u, p in zip(pixels, obj)], axis=1) * 1000
    if not np.isfinite(errors).all() or max(errors) > 4:
        raise ValueError(f"Table registration residuals in mm {errors.round(2)} exceed 4 mm")
    cam["errors_mm"] = errors.tolist()
    return cam


def fit(cam, cnt, side, h):
    # Minimise the distance of projected support lines to the entire silhouette.
    # This avoids interpreting the centre of the side faces as the top centre.
    hull = cv2.convexHull(cnt).reshape(-1, 2)
    angles = np.arange(64) * np.pi / 32
    dirs = np.stack((np.cos(angles), np.sin(angles)))
    bounds = (hull @ dirs).max(0)
    local = np.array(list(product([-0.5, 0.5], repeat=2))) * side
    dz = [0, h] if h > 0.001 else [h]

    def score(params):
        c = np.cos(params[:, 2, None])
        s = np.sin(params[:, 2, None])
        x, y = local.T
        xy = np.stack((c * x - s * y, c * y + s * x), axis=2) + params[:, None, :2]
        xyz = np.concatenate(
            [np.concatenate((xy, np.full((*xy.shape[:2], 1), cam["table_z"] + z)), 2) for z in dz],
            1,
        )
        uv = project(cam, xyz)
        residual = (uv @ dirs).max(1) - bounds
        return np.mean(residual**2, axis=1), uv

    x, y, w, r = cv2.boundingRect(cnt)
    centre = intersect(cam, [x + w / 2, y + r / 2], h / 2)
    grid = np.array(list(product(np.arange(-2, 3), np.arange(-2, 3), np.arange(-9, 9))), float)
    guess = np.r_[centre, 0.0]
    for step, deg in [(0.005, 5), (0.002, 1), (0.0006, 0.25), (0.0002, 0.05)]:
        candidates = guess + grid * [step, step, np.deg2rad(deg)]
        losses, _ = score(candidates)
        guess = candidates[losses.argmin()]
    loss, uv = score(guess[None])
    outline = cv2.convexHull(uv[0].astype("f")).reshape(-1, 2)
    intersection = cv2.intersectConvexConvex(outline, hull.astype("f"))[0]
    iou = intersection / (cv2.contourArea(outline) + cv2.contourArea(hull) - intersection)
    yaw = float((guess[2] + np.pi / 4) % (np.pi / 2) - np.pi / 4)
    return dict(
        xy=guess[:2].tolist(),
        yaw=yaw,
        iou=float(iou),
        rmse_px=float(np.sqrt(loss[0])),
        pixels=np.rint(outline).astype(int).tolist(),
    )


def plate_corner(cam, cnt, side, height):
    """Recover a small clipped corner from four visible edges, using this frame only."""
    hull = cv2.convexHull(cnt)
    polygon = cv2.approxPolyDP(hull, .006 * cv2.arcLength(hull, True), True)
    if len(polygon) != 5:
        return None
    valid = []
    for i in range(5):
        a, b, c, d, _ = np.roll(polygon.reshape(-1, 2), -i, axis=0).astype(float)
        # If b--c cuts off the corner, extend a--b and d--c to their intersection.
        lines = np.column_stack((b-a, d-c))
        if abs(np.linalg.det(lines)) < .2 * np.prod(np.linalg.norm(lines, axis=0)):
            continue
        t, u = np.linalg.solve(lines, c-a)
        if not (1 < t <= 2 and 0 < u <= 1):
            continue  # More than half of each adjacent edge must be visible.
        corner = np.rint(a + t*(b-a)).astype(np.int32)
        if np.any(corner <= 1) or np.any(corner >= np.asarray(cam["size_wh"])-1):
            continue
        restored = np.vstack((cnt, corner.reshape(1, 1, 2)))
        coverage = cv2.contourArea(cnt) / cv2.contourArea(cv2.convexHull(restored))
        if coverage < .94:
            continue
        estimate = fit(cam, restored, side, height)
        # Compare with the observed hull, not the extrapolated one.
        outline = np.asarray(estimate["pixels"], np.float32)
        overlap = cv2.intersectConvexConvex(outline, hull.astype("f"))[0]
        iou = overlap / (cv2.contourArea(outline) + cv2.contourArea(hull) - overlap)
        if iou >= .90 and estimate["rmse_px"] < 6:
            valid.append(dict(estimate, iou=float(iou), restored_corner_px=corner.tolist(),
                              visible_fraction=float(coverage)))
    return valid[0] if len(valid) == 1 else None


def detect(cam, bgr, *, home_only=False):
    if bgr is None or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or list(bgr.shape[1::-1]) != cam["size_wh"]:
        raise ValueError("Expected the configured full-size front frame")
    image = cv2.undistort(bgr, np.array(cam["K"]), np.array(cam["distortion"]))
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    masks = [
        ("blue_cube", (h >= 93) & (h < 137) & (s > 105) & (v > 45), 0.040, 0.04),
        ("red_plate", ((h < 12) | (h >= 168)) & (s > 100) & (v > 85), 0.155, 0.0005),
    ]
    result = {}
    for name, mask, side, height in masks:
        contours = cv2.findContours(mask.astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        candidates = []
        for cnt in contours:
            if cv2.contourArea(cnt) < (500 if name == "blue_cube" else 6000):
                continue
            x, y, w, r = cv2.boundingRect(cnt)
            if min(x, y) <= 1 or x + w >= image.shape[1] - 1 or y + r >= image.shape[0] - 1:
                continue
            if cv2.contourArea(cnt) / max(1, cv2.contourArea(cv2.convexHull(cnt))) < 0.88:
                continue
            estimate = fit(cam, cnt, side, height)
            if estimate["iou"] >= 0.83 and estimate["rmse_px"] < 6:
                candidates.append(estimate)
            elif name == "red_plate":
                restored = plate_corner(cam, cnt, side, height)
                if restored is not None:
                    candidates.append(restored)
        if len(candidates) != 1:
            raise ValueError(f"{name}: expected one clear object, got {len(candidates)}")
        result[name] = candidates[0]
    delta = np.subtract(result["blue_cube"]["xy"], result["red_plate"]["xy"])
    if np.linalg.norm(delta) < 0.108:
        # A release may leave the cube on the sheet. For a return only, accept
        # a fully contained footprint. The cube remains a route obstacle.
        yaw = result["red_plate"]["yaw"]
        ca, sa = np.cos(yaw), np.sin(yaw)
        centre = delta @ [[ca, -sa], [sa, ca]]
        angle = result["blue_cube"]["yaw"] - yaw
        radius = .020 * (abs(np.cos(angle)) + abs(np.sin(angle)))
        if not home_only or max(abs(centre)) + radius > .155 / 2:
            raise ValueError("Insufficient object separation")
    return result


def validate_layout(sim, objects, *, require_table=False):
    """Use the same footprint tests at scene build, registration and recheck."""
    from tools.so101_lab.day2_scene import BASE, check_bounds, check_objects, yaw

    base = sim["robot_base_pose"]
    if base != BASE:
        # The archive has a rotated base. Its scene AABB includes the surroundings.
        if require_table:
            raise ValueError("Execution needs the measured Day 2 tabletop in base_link")
        angle = yaw(base[3:])
        c, s = np.cos(angle), np.sin(angle)
        local = {name: dict(xy=(np.asarray(obj["xy"]) - base[:2]) @ [[c, -s], [s, c]],
                            yaw=obj["yaw"] - angle) for name, obj in objects.items()}
        check_objects(local)
        return
    # In a Day 2 scene the simulation collision slab defines the table.
    box = read(sim["scene_json_path"])["aabb"]
    lo, hi = np.array([box["scene_min"], box["scene_max"]], float)
    if lo.shape != (3,) or hi.shape != (3,) or hi[2] != 0:
        raise ValueError("Invalid Day 2 tabletop")
    check_bounds(np.r_[lo[:2], hi[:2]] * 1000, -lo[2] * 1000, objects)


class SceneChanged(ValueError):
    """A valid layout moved after planning. No replay has been authorized for it."""

    def __init__(self, name, shift_m, angle_rad):
        self.name = name
        self.mm = float(shift_m) * 1000
        self.degrees = float(np.degrees(angle_rad))
        super().__init__(f"Scene changed since planning: {name}, {self.mm:.1f} mm, {self.degrees:.1f} deg")


def require_fresh(original, current, *, sim=None):
    if sim is not None:
        validate_layout(sim, current, require_table=True)
    for name in ("blue_cube", "red_plate"):
        a, b = original[name], current[name]
        shift = np.linalg.norm(np.subtract(a["xy"], b["xy"]))
        angle = abs((a["yaw"] - b["yaw"] + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        if shift > 0.004 or angle > np.deg2rad(5):
            raise SceneChanged(name, shift, angle)


def register(image, camera, output, config_path=DEFAULT, key=KEY, *, require_table=False):
    output = Path(output)
    cam = read(camera)
    img = cv2.imread(str(image))
    objects = detect(cam, img)
    overlay = cv2.undistort(img, np.array(cam["K"]), np.array(cam["distortion"]))
    config = yaml.safe_load(Path(config_path).read_text())
    sim = config["local"][key]["simulation"]
    if (config["keys"] != [key] or sim["robot_uids"] != "so101_openr2s"
            or sim["control_mode"] != "pd_joint_pos" or sim["manip_object_id"] != "blue_cube"
            or sim["target_object_id"] != "red_plate" or set(sim["object_placements"]) != set(objects)
            or config["local"][key].get("task_type", "pick_and_place") != "pick_and_place"):
        raise ValueError("Expected the SO101 pick-and-place scene with one blue cube and one red plate")
    if cam.get("base", sim["robot_base_pose"]) != sim["robot_base_pose"]:
        raise ValueError("Camera registration does not match the scene base")
    validate_layout(sim, objects, require_table=require_table)
    for name, fit_result in objects.items():
        obj = sim["object_placements"][name]
        yaw = fit_result["yaw"]
        obj.update(
            position=fit_result["xy"] + [0.0],
            orientation=[float(np.cos(yaw / 2)), 0.0, 0.0, float(np.sin(yaw / 2))],
        )
        cv2.polylines(overlay, [np.array(fit_result["pixels"], np.int32)], True, (0, 255, 255), 2)
        print(
            name,
            np.round(fit_result["xy"], 4),
            round(np.rad2deg(yaw), 1),
            "deg, IoU",
            round(fit_result["iou"], 3),
        )
    output.mkdir(parents=True, exist_ok=True)
    offset = release_offset(objects["red_plate"]["xy"], sim["robot_base_pose"])
    from openreal2sim.simulation.so101_wrist import configure_wrist
    configure_wrist(sim)
    config["local"][key]["release_offset_xy_m"] = offset
    print("Release offset from plate centre (mm):", np.round(np.array(offset) * 1000, 2))
    (output / "objects.json").write_text(json.dumps(objects, indent=2))
    (output / "scene.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    if not cv2.imwrite(str(output / "overlay.jpg"), overlay):
        raise IOError(output)
    return objects
