"""Reproject the visible table and surroundings. Never change collision or robot geometry."""
import json
from pathlib import Path
import shutil
import struct

import cv2
import numpy as np
import yaml

from . import day3_scene as scene, pick, vision
from .day3_mplib import core


def encode_glb(doc, binary):
    binary += bytes(-len(binary) % 4)
    doc["buffers"] = [dict(byteLength=len(binary))]
    meta = json.dumps(doc, separators=(",", ":")).encode()
    meta += b" " * (-len(meta) % 4)
    header = struct.pack("<4sIII4s", b"glTF", 2, 28+len(meta)+len(binary), len(meta), b"JSON")
    return header + meta + struct.pack("<I4s", len(binary), b"BIN\0") + binary


def append_view(doc, data, payload):
    data.extend(bytes(-len(data) % 4))
    doc["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=len(payload)))
    data.extend(payload)
    return len(doc["bufferViews"])-1


def texture(doc, data, image, gain):
    bgr = np.clip(np.rint(image*np.asarray(gain)[::-1]), 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise IOError("PNG texture encoding failed")
    return dict(bufferView=append_view(doc, data, buf.tobytes()), mimeType="image/png")


def environment(parts):
    doc = dict(asset={"version": "2.0"}, scene=0, scenes=[{"nodes": []}], nodes=[], meshes=[],
               materials=[], images=[], textures=[], accessors=[], bufferViews=[],
               samplers=[dict(wrapS=33071, wrapT=33071)])
    data = bytearray()

    def accessor(values, kind):
        view = append_view(doc, data, values.tobytes())
        spec = dict(bufferView=view, componentType=5123 if kind == "SCALAR" else 5126,
                    count=len(values), type=kind)
        if kind == "VEC3":
            spec.update(min=values.min(0).tolist(), max=values.max(0).tolist())
        doc["accessors"].append(spec)
        return len(doc["accessors"])-1

    for j, (name, xyz, image, gain, *coordinates) in enumerate(parts):
        doc["images"].append(texture(doc, data, image, gain))
        doc["textures"].append(dict(sampler=0, source=j))
        pbr = dict(baseColorTexture=dict(index=j), metallicFactor=0., roughnessFactor=1.)
        doc["materials"].append(dict(name=name, doubleSided=True, pbrMetallicRoughness=pbr))
        uv = coordinates[0] if coordinates else [[0, 0], [0, 1], [1, 1], [1, 0]]
        attributes = dict(POSITION=accessor(xyz.astype("<f4"), "VEC3"),
                          TEXCOORD_0=accessor(np.asarray(uv, "<f4"), "VEC2"))
        indices = accessor(np.array([0, 1, 2, 0, 2, 3], "<u2"), "SCALAR")
        primitive = dict(attributes=attributes, indices=indices, mode=4, material=j)
        doc["meshes"].append(dict(name=name, primitives=[primitive]))
        doc["nodes"].append(dict(mesh=j, name=name))
        doc["scenes"][0]["nodes"].append(j)
    return encode_glb(doc, data)


def object_mesh(path, image, gain):
    """Reuse the original GLB's positions and indices. Project a crop of the top on its UVs."""
    raw = Path(path).read_bytes()
    size = struct.unpack_from("<I", raw, 12)[0]
    doc = json.loads(raw[20:20+size])
    data = bytearray(raw[size+28:])
    attrs = doc["meshes"][0]["primitives"][0]["attributes"]

    def array(attribute, dims):
        acc = doc["accessors"][attrs[attribute]]
        view = doc["bufferViews"][acc["bufferView"]]
        if acc["componentType"] != 5126 or view.get("byteStride", 4*dims) != 4*dims:
            raise ValueError(f"Expected packed float32 {attribute}")
        start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
        return np.frombuffer(data, dtype="<f4", count=acc["count"]*dims, offset=start).reshape(-1, dims)

    xy = array("POSITION", 3)[:, :2].copy()
    array("TEXCOORD_0", 2)[:] = ((xy-xy.min(0))/np.ptp(xy, axis=0))[:, ::-1]
    doc["accessors"][attrs["TEXCOORD_0"]].update(min=[0., 0.], max=[1., 1.])
    doc["images"][0] = texture(doc, data, image, gain)
    doc["samplers"] = [dict(wrapS=33071, wrapT=33071)]
    doc["textures"][0]["sampler"] = 0
    return encode_glb(doc, data)


def surface(name, pose, cam, photo):
    """Sample the central part of the upper face to limit shadows and edge contamination."""
    blue = name == "blue_cube"
    side, height, size = (.040*.78, .040, 80) if blue else (.155*.90, .0005, 300)
    y, x = np.meshgrid(*([((np.arange(size)+.5)/size-.5)*side]*2))
    c, s = np.cos(pose["yaw"]), np.sin(pose["yaw"])
    world = np.stack((pose["xy"][0]+c*x-s*y, pose["xy"][1]+s*x+c*y, np.full_like(x, height)), axis=-1)
    uv = vision.project(cam, world).astype("f")
    patch = cv2.remap(photo, uv, None, cv2.INTER_LINEAR)
    h, sat, _ = cv2.split(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV))
    valid = (((h >= 92) & (h < 138)) if blue else ((h < 12) | (h >= 168))) & (sat > 70)
    if valid.mean() < .75:
        return None, float(valid.mean())
    patch[~valid] = np.median(patch[valid], axis=0)
    return patch, float(valid.mean())


def edge_y(rear, x):
    a, b = rear
    return a[1] + (x-a[0]) * (b[1]-a[1]) / (b[0]-a[0])


def rear_edge(photo, hidden, nominal):
    """Find a straight visible edge in rectified pixels, using the CAD edge as a search prior."""
    h, w = hidden.shape
    x = np.arange(w)
    y = np.arange(h)[:, None]
    search = np.abs(y - edge_y(nominal, x)) <= .05*h
    clear = cv2.dilate(hidden, np.ones((5, 3), np.uint8)) == 0
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    gradient = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=.25)
    strength = np.where(search & clear, gradient, 0)
    peak = strength.argmax(axis=0)
    good = (strength[peak, x] > 35) & (peak > 0) & (peak < h-1)
    if good.sum() < .25*w:
        return nominal
    x, peak = x[good], peak[good]
    # Refine the gradient maximum to a subpixel location.
    left, centre, right = gradient[peak-1, x], gradient[peak, x], gradient[peak+1, x]
    ys = peak + np.clip(.5*(right-left) / np.maximum(2*centre-left-right, .01), -.5, .5)
    vx, vy, x0, y0 = cv2.fitLine(np.float32(np.c_[x, ys]), cv2.DIST_HUBER, 0, .01, .01).ravel()
    if abs(vx) < .8:
        return nominal
    inliers = np.abs(ys - (y0 + (x-x0)*vy/vx)) < 2
    if min((x[inliers] < w/3).sum(), (x[inliers] > 2*w/3).sum()) < .08*w:
        return nominal
    fit = np.polyfit(x[inliers], ys[inliers], 1)
    return np.column_stack((nominal[:, 0], np.polyval(fit, nominal[:, 0])))


def wall_envelope(body, wall):
    """Continue the two supporting sides of the silhouette across the rear background."""
    points = cv2.findNonZero(((body > 0) & wall).astype(np.uint8))
    if points is None:
        return np.zeros_like(wall)
    hull = cv2.convexHull(points)[:, 0].astype(float)
    low, high = hull[:, 1].min(), hull[:, 1].max()
    middle = low + (high-low)//2 + .5
    other = np.roll(hull, 1, axis=0)
    spans = (hull[:, 1] < middle) != (other[:, 1] < middle)
    if spans.sum() != 2:
        return (body > 0) & wall
    start = hull[spans]
    dx, dy = (other[spans] - start).T
    y, x = np.ogrid[:wall.shape[0], :wall.shape[1]]
    sides = start[:, 0] + (y - start[:, 1]) * (dx / dy)
    return wall & (y >= low) & (x >= np.floor(sides.min(1, keepdims=True))) & (x <= np.ceil(sides.max(1, keepdims=True)))


def clear_view(cam, frame, objects, q, nominal, rear=None):
    """Work entirely in rectified pixels, just like vision.detect and the virtual camera."""
    image = cv2.undistort(frame, np.array(cam["K"]), np.array(cam["distortion"]))
    body = scene.robot_mask(cam, q)
    # Include the wrist camera, wiring and residual pose error around the URDF hull.
    arm = cv2.dilate(body, np.ones((77, 133), np.uint8))
    hidden = np.zeros_like(body)
    for name, obj in objects.items():
        points = np.asarray(obj["pixels"], np.int32)
        mask = cv2.fillConvexPoly(np.zeros_like(body), points, 255)
        # A 40 mm cube casts a shadow outside its projected silhouette. Scale
        # the margin with the viewed size so it also covers closer placements.
        margin = max(21, round(.43 * np.ptp(points, axis=0).max())) if name == "blue_cube" else 21
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*margin+1, 2*margin+1))
        hidden |= cv2.dilate(mask, kernel)
    # Rectification leaves a black border. It is not a measurement of the desk.
    visible = cv2.undistort(np.full_like(hidden, 255), np.array(cam["K"]), np.array(cam["distortion"]))
    hidden[visible < 255] = 255
    if rear is None:
        rear = rear_edge(image, hidden | arm, nominal)
    y, x = np.ogrid[:hidden.shape[0], :hidden.shape[1]]
    wall = y < edge_y(rear, x)
    outline = wall_envelope(cv2.dilate(body, np.ones((77, 91), np.uint8)), wall)
    arm[wall] = np.where(outline[wall], 255, 0)
    return image, hidden | arm, rear


def illumination(image, valid, levels=1):
    """Interpolate only the slowly varying light. Invalid RGB has zero weight at every scale."""
    data = np.dstack((image, np.ones(valid.shape, np.uint8))).astype(np.float32)
    data[~valid] = 0
    pyramid = []
    while min(data.shape[:2]) > 1:
        pyramid.append(data)
        data = cv2.pyrDown(data)
    light = data[:, :, :3] / np.maximum(data[:, :, 3:], 1e-8)
    for level, data in reversed(list(enumerate(pyramid))):
        light = cv2.pyrUp(light, dstsize=data.shape[1::-1])
        if level >= levels:
            # Use a coarser estimate only when less than 20% of the filter
            # footprint is measured, otherwise follow the local boundary.
            weight = data[:, :, 3:]
            light = (data[:, :, :3] + np.maximum(.2 - weight, 0) * light) / np.maximum(weight, .2)
    return light


def wood(image, hidden, marks=()):
    """Sample clean, overlapping patches in metric table coordinates (2 px/mm)."""
    visible = hidden == 0
    if not visible.any():
        raise ValueError("No visible desk in the projected workspace")
    colour = np.median(image[visible], axis=0).astype(np.float32)
    # Keep crosses, wires and the rear edge out of the donor set.
    clean = (visible & (np.max(np.abs(image - colour), axis=2) < 38)).astype(np.uint8)
    for point in marks:
        cv2.circle(clean, tuple(np.rint(point).astype(int)), 40, 0, -1)  # 20 mm around each cross
    space = cv2.distanceTransform(np.pad(clean, 1), cv2.DIST_C, 3)[1:-1, 1:-1]
    half = min(64, int(space.max() * .75))
    if half < 4:
        raise ValueError("No unobstructed patch of desk texture")
    centres = np.argwhere(space > half)
    light = illumination(image, clean > 0)
    # Subtract the local mean only to extract detail for the donor library.
    residual = image - cv2.blur(light, (19, 19))
    # Keep physical orientation and scale. The squared weights sum to one
    # so overlapping, zero-mean patches retain the local grain contrast.
    rng = np.random.default_rng(42)
    size, overlap = 2 * half, half // 2
    taper = np.ones(size, np.float32)
    taper[:overlap] = np.sin(np.linspace(0, np.pi / 2, overlap))
    taper[-overlap:] = taper[:overlap][::-1]
    window = (taper[:, None] * taper[None, :])[:, :, None]
    h, w = hidden.shape
    field = np.zeros((h + 2 * size, w + 2 * size, 3), np.float32)
    for y in range(0, h + overlap, size - overlap):
        for x in range(0, w + overlap, size - overlap):
            i, j = centres[rng.integers(len(centres))]
            field[y:y+size, x:x+size] += residual[i-half:i+half, j-half:j+half] * window
    return light, field[overlap:overlap+h, overlap:overlap+w]


def fill(image, hidden, layers=None):
    """Leave every observed pixel intact, including real marks and lighting."""
    if not hidden.any():
        return image.copy()
    light, grain = layers if layers is not None else wood(image, hidden)
    result = image.copy()
    holes = hidden != 0
    # The first texel follows the measured boundary, then the transferred
    # grain reaches full strength within 3 mm.
    distance = cv2.distanceTransform(holes.astype(np.uint8), cv2.DIST_L2, 5)
    weight = np.clip((distance[holes] - 1) / 5, 0, 1)[:, None]
    result[holes] = np.clip(np.rint(light[holes] + weight * grain[holes]), 0, 255).astype(np.uint8)
    return result


def view(folder, session, profile, extra, automatic, xyz, plan=None):
    """Only use other placements whose marks and camera controls match this exact setup."""
    cap, marks = plan if plan is not None else pick.saved_registration(folder, session)
    cam = core.read(folder / "camera.json")
    objects = core.read(folder / "objects.json")
    q = scene.measurement(cap, session, profile)
    photo = cap / "front_latest.png"
    raw = cv2.imread(str(photo))
    nominal = vision.project(cam, xyz[[0, 3]])
    original, hidden, rear = clear_view(cam, raw, objects, q, nominal)
    merged = original.copy()
    visible = hidden == 0
    sources = [dict(capture=str(cap), sha256=core.digest(photo), visible_px=int((hidden == 0).sum()))]
    def add(other):
        reading = scene.measurement(other, session, profile)
        path = other / "front_latest.png"
        frame = cv2.imread(str(path))
        pairs = pick.follow_marks(raw, frame, marks["pairs"])
        offsets = np.array([a["pixel"] for a in pairs]) - np.array([a["pixel"] for a in marks["pairs"]])
        if max(np.linalg.norm(offsets, axis=1)) > 2:
            raise ValueError(f"Different viewpoint: {other}")
        current, mask, _ = clear_view(cam, frame, vision.detect(cam, frame), reading, nominal, rear)
        # A placement change can also change the camera's exposure. Estimate
        # its channel offsets on common desk pixels, never on a masked object.
        overlap = visible & (mask == 0)
        # A different capture can contain a different operator behind the table.
        y, x = np.ogrid[:hidden.shape[0], :hidden.shape[1]]
        take = (hidden > 0) & (mask == 0) & (y >= edge_y(rear, x))
        # A few pixels of mask drift around the arm can reveal a different chair,
        # cable or person in the second view. Reject these thin slivers.
        take = cv2.morphologyEx(take.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) > 0
        if take.any() and overlap.any():
            delta = original.astype(np.float32) - current
            same_surface = overlap & (np.max(np.abs(delta), axis=2) < 30)
            if same_surface.any():
                shift = illumination(delta, same_surface, levels=4)
                current[take] = np.clip(np.rint(current[take] + shift[take]), 0, 255)
        merged[take] = current[take]
        hidden[take] = 0
        sources.append(dict(capture=str(other), sha256=core.digest(path), recovered_px=int(take.sum())))
    for other in extra:
        add(other)
    skipped = []
    for other in automatic:
        try:
            add(other)
        except (ValueError, KeyError, OSError, AssertionError, cv2.error) as exc:
            skipped.append(dict(capture=str(other), reason=str(exc)))
    return cam, objects, original, merged, hidden, sources, skipped, rear


def project_desk(photo, hidden, matrix, size):
    # Any masked tap in a bilinear sample invalidates the entire texel.
    image = cv2.warpPerspective(photo, matrix, size)
    mask = cv2.warpPerspective(hidden.astype(np.float32), matrix, size, borderValue=255)
    return image, np.where(mask > 0, 255, 0).astype(np.uint8)


def rear_x(cam, rear, yz):
    """Intersect the viewing plane of the photographed edge with a horizontal surface."""
    pose = np.asarray(cam["world_from_camera"])
    line = np.cross(*np.c_[rear, np.ones(2)])
    normal = pose[:3, :3] @ np.asarray(cam["K"]).T @ line
    return (normal @ pose[:3, 3] - yz @ normal[1:]) / normal[0]


def clip_visual(cam, rear, rectangle):
    """Clip the back vertices and their UVs together so visible marks stay fixed."""
    vertices = rectangle.copy()
    start, end = rectangle[:2, 0]
    actual = rear_x(cam, rear, vertices[[0, 3], 1:])
    vertices[[0, 3], 0] = np.maximum(start, actual)
    uv = np.column_stack(([0, 0, 1, 1], (vertices[:, 0]-start)/(end-start)))
    return vertices, uv


def surroundings(photo, hidden, desk, rear):
    """Keep the back wall separate from the horizontal plane at the rear edge."""
    result = photo.copy()
    y, x = np.ogrid[:hidden.shape[0], :hidden.shape[1]]
    on_table = y >= edge_y(rear, x)
    holes = hidden != 0
    result[holes & on_table] = desk[holes & on_table]
    # Use a quiet, nearby background patch. It must not include the robot or desk.
    wall = holes & ~on_table
    if wall.any():
        valid = (~holes & ~on_table).astype(np.uint8)
        # A narrow invalid border after undistortion is unrelated to the arm.
        # Only use a local neighbour in that strip, never stretch it into a large hole.
        depth, labels = cv2.distanceTransformWithLabels(1-valid, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        if not valid.any():
            raise ValueError("No visible background above the desk")
        edge = wall & (depth <= 4) & ((y < 5) | (x < 5) | (x >= hidden.shape[1]-5))
        result[edge] = photo[valid > 0][labels[edge] - 1]
        wall &= ~edge
        if not wall.any():
            return result
        space = cv2.distanceTransform(np.pad(valid, 1), cv2.DIST_C, 3)[1:-1, 1:-1]
        radius = min(16, int(space.max()) - 1)
        if radius < 1:
            raise ValueError("No visible background above the desk")
        gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY).astype(np.float32)
        k = (2 * radius + 1,) * 2
        var = cv2.blur(gray ** 2, k) - cv2.blur(gray, k) ** 2
        main = cv2.erode(wall.astype(np.uint8), np.ones((11, 11), np.uint8))
        distance = cv2.distanceTransform(1-main, cv2.DIST_L2, 3)
        score = var + distance * .12
        score[space <= radius] = np.inf
        i, j = np.unravel_index(score.argmin(), score.shape)
        patch = photo[i-radius:i+radius, j-radius:j+radius]
        wy, wx = np.nonzero(wall)
        result[wall] = patch[wy % len(patch), wx % len(patch)]
    return result


def recent_views(session, cap):
    """Reuse only photos from the current registration. view() rechecks each pose."""
    anchor = session / "pick_marks.json"
    if not anchor.exists():
        return []
    paths = [Path(core.read(anchor)["capture"])]
    paths.extend(path.parent for path in sorted((session / "checks").glob("*/result.json"))
                 if path.parent.name.startswith(("pick_", "dev_S90_", "collect_live_"))
                 and path.stat().st_mtime_ns > anchor.stat().st_mtime_ns)
    return list(dict.fromkeys(path.resolve() for path in paths if path.resolve() != cap.resolve()))


def build(folder, out, session, profile, extra=(), automatic=(), *, plan=None, wrist_pose="lelab"):
    cfg = yaml.safe_load((folder / "scene.yaml").read_text())
    sim = cfg["local"][vision.KEY]["simulation"]
    from openreal2sim.simulation.so101_wrist import configure_wrist
    jaw_visual_deg = configure_wrist(sim, wrist_pose)
    meta = core.read(folder / "simulation/scene.json")
    low = np.array(meta["aabb"]["scene_min"])
    high = np.array(meta["aabb"]["scene_max"])
    xyz = np.array([[x, y, 0] for x, y in ((low[0], low[1]), (high[0], low[1]),
                                            (high[0], high[1]), (low[0], high[1]))])
    cam, objects, photo, merged, hidden, sources, skipped, rear = view(
        folder, session, profile, extra, automatic, xyz, plan)
    w, h = np.rint((high-low)[[1, 0]]*2000).astype(int)
    uv = np.array([[0, 0], [0, h-1], [w-1, h-1], [w-1, 0]], np.float32)
    pixels = vision.project(cam, xyz).astype("f")
    matrix = cv2.getPerspectiveTransform(pixels, uv)
    y, x = np.ogrid[:hidden.shape[0], :hidden.shape[1]]
    desk_mask = hidden.copy()
    desk_mask[y < edge_y(rear, x)] = 255
    measured, missing = project_desk(merged, desk_mask, matrix, (w, h))
    marks = [(np.array(pair["xy_mm"])[::-1] - low[[1, 0]]*1000)*2 for pair in cam["pairs"]]
    light, grain = wood(measured, missing, marks)
    table = fill(measured, missing, (light, grain))
    height, width = hidden.shape
    corners = np.array([[0, 0], [0, height], [width, height], [width, 0]]) - .5
    pose = np.asarray(cam["world_from_camera"])
    rays = np.c_[corners, np.ones(4)] @ np.linalg.inv(cam["K"]).T
    board = 1.4*rays @ pose[:3, :3].T + pose[:3, 3]
    # Empirical Day 2 colour gains. These affect rendering only.
    gain, far_gain = [1.2, 1.2, 1.21], [1.21, 1.2, 1.17]
    # A second plane just below z=0 fills the peripheral wrist view. Preserve
    # actual front pixels beyond the modelled collision rectangle where available.
    apron = np.array([[low[0], -1.6, -.002], [1.4, -1.6, -.002],
                      [1.4, 1.6, -.002], [low[0], 1.6, -.002]])
    apron[[0, 3], 0] = min(low[0], rear_x(cam, rear, apron[[0, 3], 1:]).min()) - .01
    pixels_per_m = 800
    extent = tuple(np.rint((apron[2]-apron[0])[[1, 0]]*pixels_per_m).astype(int))
    apron_uv = ((xyz[:, [1, 0]]-apron[0, [1, 0]])*pixels_per_m).astype("f")
    apron_pixels = vision.project(cam, xyz + [0, 0, apron[0, 2]]).astype("f")
    mapping = cv2.getPerspectiveTransform(apron_pixels, apron_uv)
    extended, unknown = project_desk(merged, desk_mask, mapping, extent)
    # Extend only illumination and clean wood, never mirror crosses or objects.
    to_apron = cv2.getPerspectiveTransform(uv, apron_uv)
    extension = cv2.warpPerspective(cv2.blur(light, (19, 19)), to_apron, extent, borderMode=cv2.BORDER_REPLICATE)
    extension += cv2.warpPerspective(grain, to_apron, extent, borderMode=cv2.BORDER_REFLECT_101)
    extension = np.clip(np.rint(extension), 0, 255).astype(np.uint8)
    extension[unknown == 0] = extended[unknown == 0]
    inverse = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    desk = cv2.warpPerspective(extension, mapping, (width, height), flags=inverse)
    cv2.warpPerspective(table, matrix, (width, height), dst=desk, flags=inverse, borderMode=cv2.BORDER_TRANSPARENT)
    backdrop = surroundings(merged, hidden, desk, rear)
    # Near-horizontal wrist rays at HOME miss the plane. Continue the visual
    # texture at its far edge, behind the front camera. No collision geometry.
    edge = apron[[1, 1, 2, 2]].copy()
    edge_height = .4
    edge[[1, 2], 2] += edge_height
    edge_texture = extension[-round(edge_height*pixels_per_m):][::-1]
    top, top_uv = clip_visual(cam, rear, xyz)
    skirt, skirt_uv = clip_visual(cam, rear, apron)
    parts = [("table", top, table, gain, top_uv), ("context", board, backdrop, far_gain),
             ("outside_fov", skirt, extension, gain, skirt_uv), ("wrist_horizon", edge, edge_texture, gain)]
    (out / "environment.glb").write_bytes(environment(parts))
    shutil.copyfile(folder / "simulation/table.glb", out / "table.glb")
    meta["background"].update(registered=str(out/"environment.glb"), collision=str(out/"table.glb"))
    core.write(out / "scene.json", meta)
    sim["scene_json_path"] = str(out / "scene.json")
    if plan is None:
        # Older registrations stored limits before the LeLab angle correction.
        # Planner scenes already start at HOME or at the measured intervention.
        scene.apply_sim_profile(cfg["local"][vision.KEY], profile[0])
    details = {}
    for name, spec in sim["object_placements"].items():
        patch, fraction = surface(name, objects[name], cam, photo)
        details[name] = dict(valid_fraction=fraction, source="original" if patch is None else "front")
        if patch is not None:
            dest = out / (name+".glb")
            dest.write_bytes(object_mesh(spec["mesh_path"], patch, gain))
            spec["mesh_path"] = str(dest)
            mat = spec["render_material"]
            mat.update(use_base_color_texture=True)
            if "base_color" in mat:
                mat["base_color"] = [1., 1., 1., 1.]
    for name, image in (("table", table), ("background", backdrop), ("hidden", hidden), ("table_missing", missing)):
        if not cv2.imwrite(str(out/(name+".png")), image):
            raise OSError(name)
    (out/"scene.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    report = dict(scene=str(folder), inputs=sources, skipped=skipped,
                  table_approx_fraction=float((missing > 0).mean()),
                  background_approx_fraction=float((hidden > 0).mean()), surfaces=details,
                  wrist=wrist_pose, jaw_visual_deg=jaw_visual_deg, outside_fov="metric wood patches + wrist horizon",
                  table_fill="measured grain + local lighting", background_fill="local patch above desk",
                  rear_edge_px=rear.tolist(),
                  rear_edge_source="projection" if np.allclose(rear, pixels[[0, 3]]) else "photo",
                  gains_rgb=[gain, far_gain], background_depth_m=1.4,
                  hashes={file.name: core.digest(file) for file in out.iterdir() if file.is_file()})
    core.write(out / "appearance.json", report)
    print("Приближённое заполнение стола, %", round(report["table_approx_fraction"]*100, 1))
    return sim
