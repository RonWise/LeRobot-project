"""Find six or eight paper crosses of the front-facing Day 2 setup on a raw LifeCam frame."""
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from openreal2sim.learning.so101.lab_toolkit.calibration import digest, save
from . import vision
from .day2_scene import BASE

LAYOUT = Path(__file__).with_name("reference") / "SO101-crosses.json"


def intersection(contour, contrast):
    """Four inward corners separate the arms. Fit both ink lines, not the paper outline."""
    hull = cv2.convexHull(contour, returnPoints=False)
    if len(hull) < 4:
        return None
    try:
        defects = cv2.convexityDefects(contour, hull)
    except cv2.error:  # A contour can touch itself at a single pixel.
        return None
    if defects is None:
        return None
    span = max(cv2.boundingRect(contour)[2:])
    corners = sorted(i for _, _, i, d in defects[:, 0] if d / 256 > max(1., .10 * span))
    if len(corners) != 4:
        return None
    pts = contour[:, 0].astype(float)
    centre = pts[corners].mean(0)
    # Opposite arms should meet through the middle, even with uneven hand-drawn ends.
    edges = np.split(pts, corners)
    arms = [*edges[1:4], np.vstack([edges[4], edges[0]])]
    tips = np.array([a[np.argmax(np.linalg.norm(a-centre, axis=1))] for a in arms])
    radii = np.linalg.norm(tips-centre, axis=1)
    if min(radii) < .20 * span:
        return None
    dirs = (tips-centre)/radii[:, None]
    if np.any((dirs[:2]*dirs[2:]).sum(axis=1) > -.75):
        return None
    # Intensity-weighted line fits use the unthresholded strokes for subpixel XY.
    y, x = np.nonzero(contrast)
    pixels = np.column_stack((x, y))
    off = pixels-centre
    nearest = np.argmax(off @ dirs.T, axis=1)
    use = np.linalg.norm(off, axis=1) > .15 * span
    normals, rhs = [], []
    for axis in (0, 1):
        sel = use & (nearest % 2 == axis)
        if sel.sum() < 4:
            return None
        w = contrast[y[sel], x[sel]].astype(float)
        mean = np.average(pixels[sel], axis=0, weights=w)
        diff = pixels[sel]-mean
        vals, vecs = np.linalg.eigh((diff.T * w) @ diff)
        if vals[0] > .09 * vals[1]:
            return None
        normals.append(vecs[:, 0])
        rhs.append(vecs[:, 0] @ mean)
    if abs(np.linalg.det(normals)) < .55:
        return None
    xy = np.linalg.solve(normals, rhs)
    if np.linalg.norm(xy-centre) <= .13 * span:
        return xy


def paper_centres(frame, black):
    """Recover faint, broken pen strokes on paper of a different tone from the desk."""
    # White paper can have little luminance contrast on wood. Use blue as well.
    blue = frame[:, :, 0]
    white = (cv2.subtract(blue, cv2.blur(blue, (65, 65))) > 13).astype(np.uint8)
    white &= (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) > 105)
    white = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    white = cv2.morphologyEx(white, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(white)[2][1:]:
        if not (13 <= min(w, h) <= max(w, h) <= 85 and area > .47*w*h and .55 < w/h < 2.4):
            continue
        r = (w*h)**.5
        yy, xx = np.indices((h, w))
        xy = np.stack((xx-(w-1)/2, yy-(h-1)/2), axis=-1)
        weight = black[y:y+h, x:x+w].astype(float)
        # Integrate each ink line through the centre of the paper. Ignore edges and tape.
        inside = ((xy / [w, h])**2).sum(2) < .41**2
        use = inside & (weight > 12)
        if use.sum() < .6*r:
            continue
        normals, offsets = [], []
        for axis in (0, 1):
            angles = np.linspace(-.65, .65, 31) + axis*np.pi/2
            n = np.stack((np.cos(angles), np.sin(angles)), axis=1)
            pts = xy[use]
            dist = pts @ n.T
            score = np.zeros((len(n), 2*int(r)+1))
            np.add.at(score, (np.arange(len(n)), np.rint(dist).astype(int)+int(r)), weight[use, None])
            scores = cv2.GaussianBlur(score, (5, 1), 1.)
            index, col = np.unravel_index(scores.argmax(), scores.shape)
            offset = col-int(r)
            select = abs(dist[:, index]-offset) <= max(1.7, r*.07)
            if abs(offset) > r*.21 or select.sum() < .35*r:
                break
            normals.append(n[index])
            offsets.append(np.average(dist[select, index], weights=weight[use][select]))
        if len(normals) != 2 or abs(np.linalg.det(normals)) < .72:
            continue
        centre = np.linalg.solve(normals, offsets)
        dist = (pts-centre) @ np.array(normals).T
        # Both strokes must extend on both sides of their crossing.
        if all(weight[use][(abs(dist[:, a]) < .08*r) & (s*dist[:, 1-a] > .09*r)].sum() > 2.2*r
               for a in range(2) for s in (-1, 1)):
            yield centre + [x+(w-1)/2, y+(h-1)/2]


def candidates(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # Local dark strokes on white paper, even on a white table or in partial shade.
    black = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11, 11), np.uint8))
    mask = (black > 42).astype(np.uint8)
    found = []
    for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 7 or max(w, h) > 85 or min(w, h) < .32*max(w, h):
            continue
        if x < 2 or y < 2 or x+w+2 >= gray.shape[1] or y+h+2 >= gray.shape[0]:
            continue
        part = black[y:y+h, x:x+w]
        local = c - np.array([x, y], np.int32)
        ink = cv2.drawContours(np.zeros_like(part), [local], -1, 1, -1)
        if not .05 < ink.mean() < .62 or part[ink > 0].mean() < 65:
            continue
        xy = intersection(local, ink*part)
        if xy is not None:
            found.append(xy + [x, y])
    for centre in paper_centres(frame, black):
        if all(np.linalg.norm(centre-p) > 5 for p in found):
            found.append(centre)
    return np.array(found, dtype=float).reshape(-1, 2)


def layout_path(count):
    if count not in (6, 8):
        raise ValueError("Expected 6 or 8 crosses")
    return LAYOUT if count == 6 else LAYOUT.with_name("SO101-crosses8.json")


def columns(uv, n):
    """Find vertical columns with the distinctive short 0–40 mm interval at the top."""
    result = []
    for a, b in combinations(uv[:, 1].argsort(), 2):
        v = uv[b]-uv[a]
        if v[1] <= abs(v[0]):
            continue
        t = (uv-uv[a]) @ v / (v @ v)
        aligned = np.linalg.norm(uv-uv[a]-t[:, None]*v, axis=1) < .10*np.linalg.norm(v)
        if n == 3:
            result.extend((a, m, b) for m in np.flatnonzero(aligned & (.25 < t) & (t < .75)))
        else:
            for near in np.flatnonzero(aligned & (.075 < t) & (t < .245)):
                result.extend((a, near, m, b) for m in np.flatnonzero(aligned & (.37 < t) & (t < .72)))
    return result


def order(points, k, count=6):
    """Identify two columns from +X. Never choose by check residual."""
    layout_path(count)
    if len(points) < count:
        raise ValueError(f"Only {len(points)} cross candidates. Show all {count} or mark manually.")
    if len(points) > 40:
        raise ValueError("Too many cross candidates. Mark the centres manually.")
    uv = cv2.undistortPoints(np.asarray(points, float)[:, None], np.array(k["K"], float),
                             np.array(k["distortion"], float))[:, 0]
    # The archive also shows an unsurveyed fourth row. In six-point mode drop it.
    for n in ([4] if count == 8 else [4, 3]):
        matches = set()
        for u, v in combinations(columns(uv, n), 2):
            left, right = sorted((u, v), key=lambda col: uv[col[1], 0])
            if max(uv[list(left), 0]) >= min(uv[list(right), 0]):
                continue
            rows = uv[list(right)] - uv[list(left)]
            heights = [uv[col[-1], 1]-uv[col[0], 1] for col in (left, right)]
            if np.any(rows[:, 0] <= abs(rows[:, 1])) or min(rows[:, 0]) <= max(heights):
                continue
            indices = [-3, -1, 0, -2] if count == 8 else [-3, -1, -2]
            matches.add(tuple(col[i] for i in indices for col in (left, right)))
        if matches:
            break
    if len(matches) != 1:
        raise ValueError(f"Expected one unambiguous layout of {count}, found {len(matches)}. Mark manually.")
    return np.asarray(points)[list(matches.pop())]


def register(frame, k, count=6):
    if frame is None or list(frame.shape[1::-1]) != k["size_wh"]:
        raise ValueError("Need an original full-resolution front photo matching intrinsics")
    if not k.get("numerical_checks_passed", True):
        raise ValueError("Intrinsics failed validation")
    layout = vision.read(layout_path(count))
    pixels = order(candidates(frame), k, count)
    pairs = [dict(xy_mm=p["xy_mm"], pixel=uv.tolist())
             for p, uv in zip(layout["points"], pixels, strict=True)]
    cam = vision.calibrate(k, BASE, pairs)
    if cam["world_from_camera"][0][3]*1000 <= max(p["xy_mm"][0] for p in pairs):
        raise ValueError("Expected the camera beyond row 3–4 on +X. Check orientation or mark manually.")
    return cam


def project_raw(cam, xyz):
    T = np.linalg.inv(cam["world_from_camera"])
    if np.any((xyz @ T[2, :3] + T[2, 3]) <= 0):
        raise ValueError("Point behind camera")
    return cv2.projectPoints(xyz, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3],
                             np.array(cam["K"], float), np.array(cam["distortion"], float))[0][:, 0]


def arm_projection(image, cam):
    """Use only the encoder reading paired with this front frame. No device access."""
    from openreal2sim.learning.so101.lab_deployment.cli import mapping
    from openreal2sim.learning.so101.tcp_contract import URDFKinematics

    urdf = Path("assets/robots/so101/so101.urdf")
    profile = Path("configs/robot/profile.json")
    if image.name == "front_latest.png":
        path = image.with_name("latest.json")
    elif image.name == "front.png":
        path = image.with_name("state.json")
    else:
        raise ValueError("For projection use front_latest.png from observe or front.png from an agent view")
    state = vision.read(path)
    if state.get("image_sha256", {}).get("front") != digest(image):
        raise ValueError("Front image does not match the recorded joint state")
    native = np.asarray(state.get("native"), float)
    if native.shape != (6,) or not np.isfinite(native).all():
        raise ValueError("Expected six finite encoder readings")
    q = mapping(Path.cwd()).model(native)
    names = ("shoulder_link", "upper_arm_link", "lower_arm_link", "wrist_link",
             "gripper_link", "finger1_tip", "finger2_tip")
    links = URDFKinematics(urdf).links(q)
    xyz = np.stack([links[name][:3, 3] for name in names])
    if path.name == "latest.json":
        if (state.get("profile_sha256") != digest(profile)
                or not np.allclose(q, state.get("model_rad", np.nan), rtol=0, atol=1e-6)):
            raise ValueError("Incompatible pose or profile. Use observe --verify-optics.")
    elif (state.get("view") != image.parent.name
          or not np.allclose(xyz[-2:]*1000, state.get("tips_mm", np.nan), rtol=0, atol=.01)):
        raise ValueError("Agent view or fingertip geometry changed")
    return dict(pixels=dict(zip(names, project_raw(cam, xyz).tolist())), model_rad=q.tolist(),
                state_sha256=digest(path), profile_sha256=digest(profile), urdf_sha256=digest(urdf))


def overlay(frame, cam, arm=None):
    """Draw in raw pixels, including lens distortion. Compare O with the real front edge."""
    out = frame.copy()
    xyz = np.array([[0, 0, 0], [92, 0, 0], [0, 82, 0], [64.64, 0, 0],
                    [64.64, -30.63, 0], [64.64, 30.63, 0]]) / 1000
    uv = project_raw(cam, xyz)
    if arm:
        joints = np.rint(list(arm["pixels"].values())).astype(np.int32)
        color = (255, 215, 30)
        cv2.polylines(out, [joints[:5]], False, color, 2, cv2.LINE_AA)
        for tip in joints[-2:]:
            cv2.line(out, joints[4], tip, color, 1, cv2.LINE_AA)
            cv2.circle(out, tip, 6, (255, 80, 250), 2, cv2.LINE_AA)
        for joint in joints[:5]:
            cv2.circle(out, joint, 4, color, 2, cv2.LINE_AA)
    base, x, y, origin, left, right = np.rint(uv).astype(int)

    def label(point, text, color):
        for line, width in [((0, 0, 0), 4), (color, 2)]:
            cv2.putText(out, text, point, cv2.FONT_HERSHEY_SIMPLEX, .65, line, width, cv2.LINE_AA)

    for p, name, color in [(x, "+X", (50, 50, 255)), (y, "+Y", (70, 255, 75))]:
        cv2.arrowedLine(out, base, p, color, 3, cv2.LINE_AA)
        label(p+[4, 8], name, color)
    cv2.line(out, left, right, (255, 255, 255), 2)
    cv2.circle(out, origin, 4, (255, 255, 255), -1)
    label(origin+[6, -7], "O", (255, 255, 255))
    for i, (p, error) in enumerate(zip(cam["pairs"], cam["errors_mm"]), 1):
        centre = np.rint(p["pixel"]).astype(int)
        color = (0, 230, 255) if i > len(cam["pairs"])-2 else (130, 255, 70)
        cv2.circle(out, centre, 7, color, 2, cv2.LINE_AA)
        label(centre+[10, -12], f"{i}  {error:.1f} mm", color)
    return out


def write(image, k, output, source, project_arm=False, count=6):
    preview = output.with_suffix(".png")
    if output.suffix != ".json":
        raise ValueError("Use a new .json file for automatic landmarks")
    if output.exists() or preview.exists():
        raise FileExistsError(f"Choose a new name for {output} and {preview}")
    frame = cv2.imread(str(image), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    cam = register(frame, k, count)
    arm = arm_projection(image, cam) if project_arm else None
    if digest(image) != source["image_sha256"]:
        raise ValueError("Front image changed during registration")
    ok, encoded = cv2.imencode(".png", overlay(frame, cam, arm))
    if not ok:
        raise OSError("Could not encode the cross preview")
    output.parent.mkdir(exist_ok=True, parents=True)
    with preview.open("xb") as f:
        f.write(encoded.tobytes())
    save(output, dict(pairs=cam["pairs"], source=source, reused_fit=False,
                      arm_projection=arm, method="paper_crosses_front", layout_sha256=digest(layout_path(count)),
                      errors_mm=cam["errors_mm"], world_from_camera=cam["world_from_camera"]))
    print(f"Контроль {count-1} и {count}, мм", np.round(cam["errors_mm"][-2:], 2))
    print("Сверьте нумерацию, оси и точку O с основанием на", preview)
