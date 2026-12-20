"""Supervised direct return in joint space for an empty SO-101.

The scene is expressed in base_link millimetres. Use the complete tabletop as
a plane and model objects above it as padded boxes. Check the collision meshes
on the proposed path and again on live measurements and quantized commands.
"""
from itertools import combinations, product
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ..embodiment import RAD_PER_TICK
from ..tcp_contract import URDFKinematics
from .core import check_home_positions, home_limits, relative_limits, require_home
from .home_feedback import _native


def _shapes(urdf):
    # Keep one bounding box per collision shape, in its own mesh axes.
    for link in ET.parse(urdf).findall("link"):
        for coll in link.findall("collision"):
            mesh = coll.find("geometry/mesh")
            if mesh is None or not mesh.get("filename", "").endswith(".obj"):
                raise ValueError("Unsupported HOME collision geometry")
            with (urdf.parent / mesh.get("filename")).open() as f:
                v = np.array([s.split()[1:4] for s in f if s.startswith("v ")], float)
            v *= np.fromstring(mesh.get("scale", "1 1 1"), sep=" ")
            origin = coll.find("origin")
            rot = Rotation.from_euler("xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")).as_matrix()
            corners = np.array(list(product(*zip(v.min(0), v.max(0)))))
            xyz = corners @ rot.T + np.fromstring(origin.get("xyz"), sep=" ")
            if xyz.shape != (8, 3) or not np.isfinite(xyz).all():
                raise ValueError("Invalid collision mesh")
            yield link.get("name"), xyz * 1000


class HomeRoute:
    def __init__(self, root, b, scene):
        self.b = b
        self.origin = np.asarray(scene["start_native"], float)
        self.midpoint_fraction = None
        if "midpoint_fraction" in scene:
            fraction = np.asarray(scene["midpoint_fraction"], float)
            if (fraction.shape != (6,) or not np.isfinite(fraction).all()
                    or np.any((fraction < 0) | (fraction > 1))):
                raise ValueError("Invalid HOME waypoint fractions")
            self.midpoint_fraction = fraction
        self.floor = float(scene["surface_z_mm"])
        self.objects = np.asarray(scene["boxes_mm"], float)
        if (scene.get("frame") != "base_link" or self.origin.shape != (6,)
                or not np.isfinite(self.origin).all() or not np.isfinite(self.floor) or self.floor < 0
                or self.objects.ndim != 3 or self.objects.shape[1:] != (2, 3) or not len(self.objects)
                or not np.isfinite(self.objects).all() or np.any(self.objects[:, 0] >= self.objects[:, 1])):
            raise ValueError("Invalid HOME scene, expected base_link and padded [min,max] boxes in mm")
        path = root / "assets/robots/so101/so101.urdf"
        self.kin = URDFKinematics(path)
        self.links, self.corners = zip(*_shapes(path))
        self.corners = np.stack(self.corners)
        self.moving = np.array([link != self.kin.root for link in self.links])
        disabled = {frozenset((e.get("link1"), e.get("link2")))
                    for e in ET.parse(path.with_suffix(".srdf")).findall("disable_collisions")}
        pairs = [(i, j) for i, j in combinations(range(len(self.links)), 2)
                 if self.links[i] != self.links[j] and frozenset((self.links[i], self.links[j])) not in disabled]
        self.left, self.right = np.array(pairs).T

    def check(self, native):
        f = self.kin.links(self.b.model(np.atleast_2d(native)))
        pose = np.stack([f[link] for link in self.links], axis=1)
        world = self.corners @ pose[..., :3, :3].swapaxes(-1, -2) + 1000 * pose[..., None, :3, 3]
        lo, hi = world.min(2), world.max(2)
        floor = lo[:, self.moving, 2].min() - self.floor
        gap = np.maximum(lo[:, :, None] - self.objects[:, 1],
                         self.objects[:, 0] - hi[:, :, None]).max(-1).min()
        i, j = self.left, self.right
        own = np.maximum(lo[:, i] - hi[:, j], lo[:, j] - hi[:, i]).max(-1).min()
        stats = dict(surface_mm=float(floor), objects_mm=float(gap), self_mm=float(own))
        if not all(np.isfinite(v) and v > 0 for v in stats.values()):
            raise ValueError(f"HOME route has no clear box separation: {stats}")
        return stats

    def verify_start(self, q, tolerance):
        if np.any(np.abs(q - self.origin) > tolerance):
            raise ValueError("HOME start changed since the scene observation")
        self.check(q)

    def plan(self, b, c, urdf, start, target):
        tolerance = home_limits(c, "settle_tolerance")
        tracking = home_limits(c, "max_tracking_error")
        relative = relative_limits(c)
        if relative is not None:
            tracking = np.minimum(tracking, [relative[n] for n in b.names])
        self.verify_start(start, tolerance)
        require_home(b, target, c)
        check_home_positions(b, c, urdf, np.stack((start, target)))
        unit = RAD_PER_TICK / np.abs(b.mapping.scale)
        stride = np.floor(np.minimum(home_limits(c, "max_speed") / c["fps"], tracking / 2) / unit + 1e-9)
        origin, aim = np.rint(b.mapping.encoder_ticks(np.stack((start, target)))).astype(int)
        if np.any((stride == 0) & (origin != aim)):
            raise ValueError("HOME speed is below one encoder count per cycle")
        # An optional intermediate pose lets some joints arrive earlier.
        # Each segment stays monotone and stops smoothly at both ends.
        points = [origin]
        if self.midpoint_fraction is not None:
            points.append(np.rint(origin + (aim - origin) * self.midpoint_fraction).astype(int))
        points.append(aim)
        segments = []
        for left, right in zip(points, points[1:]):
            count = max(1, int(np.ceil(1.5 * np.max(np.abs(right - left) / np.maximum(stride, 1)))))
            t = np.arange(1, count + 1)[:, None] / count
            segments.append(np.rint(left + (right - left) * t*t*(3 - 2*t)).astype(int))
        ticks = np.concatenate(segments)
        if np.any(np.abs(np.diff(ticks, axis=0, prepend=origin[None])) > stride):
            raise ValueError("Quantized route exceeds HOME speed")
        path = _native(b, ticks)
        path[-1] = target
        check_home_positions(b, c, urdf, path)
        all_q = np.vstack((start, path))
        self.clearance = self.check(np.vstack((all_q, (all_q[1:] + all_q[:-1]) / 2)))
        self.clearance["tip_midpoint_delta_mm"] = (
            1000 * np.diff(self.kin.midpoint(b.model(all_q[[0, -1]])), axis=0)[0]).tolist()
        return path, tracking, tolerance
